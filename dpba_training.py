import torch

from models.dpba import DPBAConfig, install_dpba, json_digest, tensor_digest
from dpba_offline import SUPPORTED_DATASETS


CLI_FIELDS = {
    "enabled": ("dpba", ("--dpba", "--no-dpba")),
    "dictionary_mode": ("dpba_dictionary_mode", ("--dpba-dictionary-mode",)),
    "adjustment": ("dpba_adjustment", ("--dpba-adjustment",)),
    "hidden_dim": ("dpba_hidden_dim", ("--dpba-hidden-dim",)),
    "prior": ("dpba_prior", ("--dpba-prior",)),
    "strength": ("dpba_strength", ("--dpba-strength",)),
    "control": ("dpba_control", ("--dpba-control",)),
    "seed": ("dpba_seed", ("--dpba-seed",)),
}


def supplied(argv, names):
    return any(arg == n or arg.startswith(n + "=") for arg in argv for n in names)


def add_dpba_arguments(parser):
    import argparse
    parser.add_argument("--dpba", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--dpba-dictionary-mode", choices=("domain",), default=None)
    parser.add_argument("--dpba-adjustment", choices=("statistic",), default=None)
    parser.add_argument("--dpba-hidden-dim", type=int, default=None)
    parser.add_argument("--dpba-prior", choices=("empirical", "uniform"), default=None)
    parser.add_argument("--dpba-strength", type=float, default=None)
    parser.add_argument("--dpba-control", choices=("domain", "adapter_only", "free_condition", "random_partition"), default=None)
    parser.add_argument("--dpba-seed", type=int, default=None)
    parser.add_argument("--dpba-build-batch-size", type=int, default=64)
    parser.add_argument("--dpba-build-only", action="store_true")


def resolve_dpba_config(args, argv, saved=None):
    restoring = saved is not None
    if restoring:
        config = DPBAConfig.from_dict(saved["dpba_config"]) if "dpba_config" in saved else DPBAConfig()
        for field, (attr, names) in CLI_FIELDS.items():
            value = getattr(config, field)
            if supplied(argv, names) and getattr(args, attr) != value:
                raise ValueError(f"{names[0]} conflicts with saved DPBA configuration")
            setattr(args, attr, value)
    else:
        values = {}
        for field, (attr, _) in CLI_FIELDS.items():
            value = getattr(args, attr)
            if value is not None:
                values[field] = value
        values["enabled"] = args.dpba is True
        config = DPBAConfig(**values)
    if not config.enabled:
        defaults = DPBAConfig()
        for field, (attr, names) in CLI_FIELDS.items():
            if field != "enabled" and supplied(argv, names) and getattr(args, attr) != getattr(defaults, field):
                raise ValueError("Nondefault DPBA options require --dpba")
        if args.dpba_build_only or args.dpba_build_batch_size != 64:
            raise ValueError("DPBA build options require --dpba")
    else:
        if args.arch != "dinov2_vitb14" or args.dataset not in SUPPORTED_DATASETS:
            raise ValueError("DPBA requires DINOv2 with PACS, VLCS, OfficeHome or DomainNet")
        if args.start_epoch != 0 or (args.eval_path and not args.evaluate):
            raise ValueError("DPBA supports new training or --evaluate; optimizer resume is unavailable")
        if args.dpba_build_only and (args.evaluate or args.eval_path):
            raise ValueError("--dpba-build-only requires new training")
        if args.evaluate and (not restoring or "dpba_metadata" not in saved):
            raise ValueError("DPBA evaluation requires a complete checkpoint")
        if not args.evaluate and not (args.vit_auto_lr or args.vit_replay_plan):
            raise ValueError("DPBA training requires --vit-auto-lr or --vit-replay-plan")
        if args.dpba_build_batch_size < 1:
            raise ValueError("DPBA build batch size must be positive")
    args.dpba = config.enabled
    return config


def validate_metadata(metadata, config, feature_mode=None, source_domains=None, provenance=None):
    if not isinstance(metadata, dict) or metadata.get("schema_version") != (2 if config.dictionary_encoder == "frozen_pretrained_resnet50" else 1):
        raise ValueError("Invalid DPBA metadata schema")
    if metadata.get("config") != config.as_dict() or metadata.get("config_sha256") != json_digest(config.as_dict()):
        raise ValueError("DPBA configuration metadata mismatch")
    if metadata.get("stage") not in ("stage1", "stage2") or metadata.get("dataset") not in SUPPORTED_DATASETS:
        raise ValueError("Invalid DPBA data stage")
    mode = metadata.get("feature_mode")
    expected = {"resnet_layer4_gap": 2048} if config.dictionary_encoder == "frozen_pretrained_resnet50" else {"cls": 768, "concat": 3840}
    if mode not in expected or metadata.get("feature_dim") != expected[mode]:
        raise ValueError("DPBA feature metadata mismatch")
    if feature_mode is not None and mode != feature_mode:
        raise ValueError("DPBA feature mode mismatch")
    domains = metadata.get("source_domains")
    if not isinstance(domains, list) or not domains or len(set(domains)) != len(domains):
        raise ValueError("DPBA source domains must be distinct")
    if source_domains is not None and domains != source_domains:
        raise ValueError("DPBA source domain order mismatch")
    if provenance is not None and metadata.get("provenance") != provenance:
        raise ValueError("DPBA model provenance mismatch")
    for key in ("tensor_sha256", "pretrained_state_sha256", "manifest_sha256", "partition_sha256", "dictionary_file_sha256"):
        value = metadata.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("DPBA missing valid " + key)
    manifest = metadata.get("source_manifest")
    if not isinstance(manifest, dict) or json_digest(manifest) != metadata["manifest_sha256"]:
        raise ValueError("DPBA source manifest mismatch")
    mapping = metadata.get("class_to_idx")
    if (not isinstance(mapping, dict) or not mapping or any(not isinstance(k, str) or type(v) is not int for k, v in mapping.items())
            or sorted(mapping.values()) != list(range(len(mapping))) or manifest.get("class_to_idx") != mapping):
        raise ValueError("DPBA class mapping metadata mismatch")
    if metadata.get("transform") != config.dictionary_transform:
        raise ValueError("DPBA dictionary transform mismatch")
    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("DPBA manifest requires source records")
    keys = set()
    counts = [0] * len(domains)
    for record in records:
        if not isinstance(record, dict) or set(record) != {"domain", "path", "label", "sha256"}:
            raise ValueError("Invalid DPBA source record")
        if record["domain"] not in domains or record["label"] not in mapping.values():
            raise ValueError("DPBA manifest source or label mismatch")
        key = (record["domain"], record["path"])
        if key in keys:
            raise ValueError("Duplicate DPBA manifest sample")
        keys.add(key)
        counts[domains.index(record["domain"])] += 1
    if min(counts) <= 0 or metadata.get("counts") != counts:
        raise ValueError("DPBA metadata counts mismatch")
    prior = torch.tensor(metadata.get("priors", []), dtype=torch.float32)
    expected = torch.tensor(counts).float()
    expected = expected / expected.sum() if config.prior == "empirical" else torch.full_like(expected, 1 / len(domains))
    if prior.shape != expected.shape or not torch.allclose(prior, expected, atol=1e-7, rtol=1e-6):
        raise ValueError("DPBA metadata prior mismatch")


def check_rebuilt_dictionary(planned, actual):
    for field in ("config", "source_domains", "class_to_idx", "feature_mode", "feature_dim", "pretrained_state_sha256", "dataset", "transform"):
        if planned.get(field) != actual.get(field):
            raise ValueError("DPBA stage2 dictionary differs at " + field)
    actual_records = {(r["domain"], r["path"]): r for r in actual["source_manifest"]["records"]}
    for record in planned["source_manifest"]["records"]:
        if actual_records.get((record["domain"], record["path"])) != record:
            raise ValueError("DPBA stage2 sources changed or omit a stage1 source sample")


def restore_dpba_head(network, checkpoint, config):
    metadata = checkpoint.get("dpba_metadata")
    validate_metadata(metadata, config, feature_mode=network.feature_mode,
                      provenance=checkpoint.get("model_provenance"))
    if metadata["dataset"] != checkpoint.get("dataset") or metadata["class_to_idx"] != checkpoint.get("class_to_idx"):
        raise ValueError("DPBA checkpoint data identity mismatch")
    state = checkpoint["state_dict"]
    dictionary = {}
    for name in ("prototypes", "priors", "counts"):
        value = state.get("module.dpba_head." + name)
        if not isinstance(value, torch.Tensor):
            raise ValueError("DPBA checkpoint missing dictionary buffer: " + name)
        dictionary[name] = value
    if tensor_digest(dictionary) != metadata["tensor_sha256"]:
        raise ValueError("DPBA checkpoint dictionary digest mismatch")
    if dictionary["counts"].tolist() != metadata["counts"] or dictionary["priors"].tolist() != metadata["priors"]:
        raise ValueError("DPBA checkpoint counts/prior mismatch")
    if dictionary["prototypes"].shape[0] != len(metadata["source_domains"]):
        raise ValueError("DPBA checkpoint domain count mismatch")
    phase = checkpoint.get("training_state", {}).get("phase")
    active = state.get("module.dpba_head.dpba_active")
    if (not isinstance(active, torch.Tensor) or active.dtype != torch.bool or active.shape != ()
            or phase not in ("warmup", "finetune") or bool(active) != (phase == "finetune")):
        raise ValueError("DPBA checkpoint effective phase mismatch")
    install_dpba(network, config, dictionary, metadata)


def dpba_checkpoint_metadata(averaged):
    network = averaged.network_sma.module if isinstance(averaged.network_sma, torch.nn.DataParallel) else averaged.network_sma
    head = getattr(network, "dpba_head", None)
    if head is None:
        return {}
    return {"dpba_config": head.config.as_dict(), "dpba_metadata": network.dpba_metadata,
            "class_to_idx": network.dpba_metadata["class_to_idx"],
            "dataset": network.dpba_metadata["dataset"]}
