import hashlib
import json
import math
import string
from pathlib import Path

from vit_training import ViTTrainingConfig
from models.dvca import DVCAConfig
from models.dpba import DPBAConfig
from dpba_training import validate_metadata
from models.cifa import CIFAConfig
from cifa_training import validate_metadata as validate_cifa_metadata
from privacy import public_path


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _finite_lr(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return float(value)


def load_replay_plan(path):
    """Read a baseline or DVCA plan and return validated data and SHA-256."""
    path = Path(path).expanduser().resolve()
    try:
        contents = path.read_bytes()
        plan = json.loads(contents)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read ViT replay plan {path}: {exc}") from exc
    if (not isinstance(plan, dict) or type(plan.get("format_version")) is not int
            or plan["format_version"] not in (1, 2, 5, 6)):
        raise ValueError("ViT replay plan requires format_version 1, 2, 5 or 6")
    if plan["format_version"] < 5 and ("dpba_config" in plan or "dpba_metadata" in plan):
        raise ValueError("DPBA requires format_version 5")
    if plan["format_version"] == 5:
        dpba = DPBAConfig.from_dict(plan.get("dpba_config"))
        if not dpba.enabled:
            raise ValueError("Version-five plan requires enabled DPBA")
        if "dvca_config" not in plan:
            raise ValueError("Version-five plan requires complete DVCA config")
        metadata = plan.get("dpba_metadata")
        validate_metadata(metadata, dpba, plan.get("feature_mode", "concat"),
                          plan.get("source_domains"), plan.get("model_provenance"))
        if (metadata["stage"] != "stage1" or metadata["dataset"] != plan.get("dataset")
                or metadata["class_to_idx"] != plan.get("class_to_idx")
                or len(metadata["class_to_idx"]) != plan.get("model_provenance", {}).get("num_classes")
                or metadata["split_seed"] != plan.get("split_seed")
                or metadata["train_fraction"] != plan.get("train_fraction")
                or not 0 < metadata["train_fraction"] < 1):
            raise ValueError("DPBA plan stage/data identity mismatch")
    if plan["format_version"] < 6 and ("cifa_config" in plan or "cifa_metadata" in plan):
        raise ValueError("CIFA requires format_version 6")
    if plan["format_version"] == 6:
        cifa = CIFAConfig.from_dict(plan.get("cifa_config"))
        dpba = DPBAConfig.from_dict(plan.get("dpba_config"))
        if not cifa.enabled:
            raise ValueError("Version-six requires enabled CIFA")
        dvca = plan.get("dvca_config")
        if not isinstance(dvca, dict) or set(dvca) != set(DVCAConfig.__dataclass_fields__):
            raise ValueError("Version-six requires complete DVCA config")
        if plan.get("training_views") != (2 if dvca["enabled"] else 1) or plan.get("classification_composition") != cifa.classification_composition:
            raise ValueError("CIFA composition/views mismatch")
        for name, cfg, validator in (("cifa", cifa, validate_cifa_metadata), ("dpba", dpba, validate_metadata)):
            if not cfg.enabled:
                if name + "_metadata" in plan: raise ValueError("Disabled adapter has metadata")
                continue
            m = plan.get(name + "_metadata")
            validator(m, cfg, plan.get("feature_mode", "concat"), plan.get("source_domains"), plan.get("model_provenance"))
            if (m["stage"] != "stage1" or m["dataset"] != plan.get("dataset") or m["class_to_idx"] != plan.get("class_to_idx")
                    or len(m["class_to_idx"]) != plan.get("model_provenance", {}).get("num_classes")
                    or m["split_seed"] != plan.get("split_seed") or m["train_fraction"] != plan.get("train_fraction")
                    or not 0 < m["train_fraction"] < 1):
                raise ValueError(name.upper() + " plan stage/data identity mismatch")
    if plan["format_version"] == 1 and "dvca_config" in plan:
        raise ValueError("Version-one plans cannot contain DVCA config")
    if plan["format_version"] == 2 and "dvca_config" not in plan:
        raise ValueError("DVCA plans require DVCA config")
    if plan["format_version"] in (2, 5, 6) and "dvca_config" in plan:
        dvca_data = plan.get("dvca_config")
        if not isinstance(dvca_data, dict) or set(dvca_data) != set(DVCAConfig.__dataclass_fields__):
            raise ValueError("DVCA plans require a complete DVCA config")
        try:
            dvca_config = DVCAConfig(**dvca_data)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid DVCA config: {exc}") from exc
        if plan["format_version"] == 2 and not dvca_config.enabled:
            raise ValueError("Version-two plans require DVCA enabled")
    required = (
        "dataset", "source_domains", "training_batch_size", "vit_config",
        "averaging_state", "model_provenance", "completed_updates",
        "stop_update", "stop_reason", "lr_events",
    )
    missing = [name for name in required if name not in plan]
    if missing:
        raise ValueError(f"ViT replay plan is missing: {', '.join(missing)}")
    if not isinstance(plan["dataset"], str) or not plan["dataset"]:
        raise ValueError("ViT replay plan dataset must be a name")
    sources = plan["source_domains"]
    if not isinstance(sources, list) or not sources or any(
        not isinstance(domain, str) or not domain for domain in sources
    ) or len(sources) != len(set(sources)):
        raise ValueError("ViT replay plan source_domains must be distinct names")
    _positive_int(plan["training_batch_size"], "training_batch_size")
    split_seed = plan.get("split_seed", 42)
    if type(split_seed) is not int or split_seed < 0:
        raise ValueError("split_seed must be a nonnegative integer")
    stop = _positive_int(plan["stop_update"], "stop_update")
    if plan["completed_updates"] != stop or type(plan["completed_updates"]) is not int:
        raise ValueError("completed_updates must equal stop_update")
    if plan["stop_reason"] not in ("third_decay", "max_updates"):
        raise ValueError("ViT replay plan has an invalid stop_reason")

    config_data = plan["vit_config"]
    if not isinstance(config_data, dict):
        raise ValueError("vit_config must be an object")
    missing_config = (set(ViTTrainingConfig.__dataclass_fields__) - {"optimizer"}
                      - set(config_data))
    if missing_config:
        raise ValueError(f"vit_config is missing: {', '.join(sorted(missing_config))}")
    try:
        config = ViTTrainingConfig(**config_data)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid vit_config: {exc}") from exc
    for name in ("warmup", "lars", "attention_tuning"):
        if type(getattr(config, name)) is not bool:
            raise ValueError(f"vit_config.{name} must be a boolean")
    if type(config.warmup_steps) is not int:
        raise ValueError("vit_config.warmup_steps must be an integer")
    for name in ("warmup_lr", "finetune_lr", "weight_decay", "momentum", "trust_coefficient"):
        _finite_lr(getattr(config, name), f"vit_config.{name}")

    averaging = plan["averaging_state"]
    if not isinstance(averaging, dict) or type(averaging.get("enabled")) is not bool:
        raise ValueError("averaging_state.enabled must be a boolean")
    _positive_int(averaging.get("start_update"), "averaging_state.start_update")

    provenance = plan["model_provenance"]
    if not isinstance(provenance, dict):
        raise ValueError("model_provenance must be an object")
    if "weights_sha256" not in provenance:
        raise ValueError("model_provenance.weights_sha256 is missing")
    for name in ("hub_repo", "hub_entrypoint", "weights"):
        if not isinstance(provenance.get(name), str) or not provenance[name]:
            raise ValueError(f"model_provenance.{name} must be a string")
    _positive_int(provenance.get("num_classes"), "model_provenance.num_classes")
    _positive_int(provenance.get("feature_dim"), "model_provenance.feature_dim")
    feature_mode = plan.get("feature_mode", "concat")
    if feature_mode not in ("concat", "cls"):
        raise ValueError("feature_mode must be concat or cls")
    if ("feature_mode" in provenance
            and provenance["feature_mode"] != feature_mode):
        raise ValueError("model_provenance.feature_mode conflicts with feature_mode")
    if provenance["feature_dim"] != (768 if feature_mode == "cls" else 3840):
        raise ValueError("model_provenance.feature_dim conflicts with feature_mode")
    manifest_path = plan.get("ablation_manifest_path")
    manifest_sha = plan.get("ablation_manifest_sha256")
    if (manifest_path is None) != (manifest_sha is None):
        raise ValueError("Ablation manifest path and SHA-256 must appear together")
    if manifest_path is not None:
        if not isinstance(manifest_path, str) or not manifest_path:
            raise ValueError("ablation_manifest_path must be a path")
        if (not isinstance(manifest_sha, str) or len(manifest_sha) != 64
                or any(char not in string.hexdigits for char in manifest_sha)):
            raise ValueError("ablation_manifest_sha256 must be a SHA-256 digest")
    if plan.get("monitor", "loss") not in ("loss", "accuracy"):
        raise ValueError("Auto-LR monitor must be loss or accuracy")
    if provenance.get("weights_sha256") is not None and (
        not isinstance(provenance["weights_sha256"], str)
        or len(provenance["weights_sha256"]) != 64
        or any(char not in string.hexdigits for char in provenance["weights_sha256"])
    ):
        raise ValueError("model_provenance.weights_sha256 must be a SHA-256 digest")

    events = plan["lr_events"]
    if not isinstance(events, list) or not events:
        raise ValueError("lr_events must be a nonempty list")
    previous_update = 0
    previous_lr = None
    boundary = config.warmup_steps + 1 if config.warmup else 1
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            raise ValueError("Each lr_events entry must be an object")
        update = _positive_int(event.get("update"), "lr_events.update")
        lr = _finite_lr(event.get("lr"), "lr_events.lr")
        if update <= previous_update or update > stop:
            raise ValueError("lr_events updates must increase and not exceed stop_update")
        if index == 0:
            expected = config.warmup_lr if config.warmup else config.finetune_lr
            if update != 1 or lr != expected:
                raise ValueError("The first lr_events entry must match the initial phase")
        elif config.warmup and update < boundary:
            raise ValueError("No learning-rate event is allowed during warmup")
        elif config.warmup and update == boundary:
            if lr != config.finetune_lr:
                raise ValueError("The finetune boundary must use vit_config.finetune_lr")
        elif lr >= previous_lr:
            raise ValueError("Finetune learning-rate events must be actual decreases")
        previous_update, previous_lr = update, lr
    if config.warmup and stop >= boundary and not any(
        event["update"] == boundary for event in events
    ):
        raise ValueError("lr_events is missing the finetune boundary")

    return plan, hashlib.sha256(contents).hexdigest(), str(path), config


def check_model_provenance(planned, actual):
    """Verify that stage two starts from the same pretrained model source."""
    for key in ("hub_repo", "hub_entrypoint", "num_classes", "feature_dim"):
        if planned[key] != actual.get(key):
            raise ValueError(f"DINOv2 model provenance differs at {key}")
    if "feature_mode" in planned and planned["feature_mode"] != actual.get("feature_mode"):
        raise ValueError("DINOv2 model provenance differs at feature_mode")
    expected_hash = planned.get("weights_sha256")
    actual_hash = actual.get("weights_sha256")
    if expected_hash is not None:
        if actual_hash != expected_hash:
            raise ValueError("DINOv2 pretrained weights SHA-256 differs from the plan")
    elif actual_hash is not None or planned["weights"] != actual.get("weights"):
        raise ValueError("DINOv2 pretrained weight source differs from the plan")


class ViTLRReplay:
    """Apply a validated plan before each one-based parameter update."""

    def __init__(self, plan, plan_path, plan_sha256):
        self.stop_update = plan["stop_update"]
        self.events = {event["update"]: float(event["lr"]) for event in plan["lr_events"]}
        self.plan_path = plan_path
        self.plan_sha256 = plan_sha256
        self.source_domains = list(plan["source_domains"])
        self.training_batch_size = plan["training_batch_size"]
        self.applied_events = []
        self.completed_updates = 0

    def apply_before_update(self, update, optimizer):
        if update != self.completed_updates + 1 or update > self.stop_update:
            raise ValueError("ViT replay updates must be consecutive and within the plan")
        if update in self.events:
            lr = self.events[update]
            for group in optimizer.param_groups:
                group["lr"] = lr
            self.applied_events.append({"update": update, "lr": lr})

    def finish_update(self, update):
        if update != self.completed_updates + 1:
            raise ValueError("ViT replay updates must be consecutive")
        self.completed_updates = update

    def metadata(self):
        return {
            "plan_path": public_path(self.plan_path),
            "plan_sha256": self.plan_sha256,
            "stop_update": self.stop_update,
            "completed_updates": self.completed_updates,
            "source_domains": list(self.source_domains),
            "training_batch_size": self.training_batch_size,
            "applied_events": list(self.applied_events),
        }
