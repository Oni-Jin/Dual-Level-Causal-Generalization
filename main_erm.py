import argparse
import json
import os
import random
import shutil
import sys
import time
import warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
import torch.utils.data.distributed
import torchvision.transforms as transforms
from data.dataset import construct_dataset, construct_dpba_evaluation_dataset
from data.transforms import TwoViewTransform
from models.dinov2_classifier import create_dinov2_classifier
from models.dvca import DVCAConfig, supervised_contrastive_loss
from models.dpba import install_dpba, set_dpba_phase
from models.cifa import install_cifa, set_cifa_phase
from cifa_offline import build_cifa_dictionary
from cifa_training import (add_cifa_arguments, resolve_cifa_config, restore_cifa_head,
                           check_rebuilt_dictionary as check_cifa_rebuilt, cifa_checkpoint_metadata)
from dpba_offline import build_dpba_dictionary, class_mapping
from dpba_training import (add_dpba_arguments, resolve_dpba_config, restore_dpba_head,
                           check_rebuilt_dictionary, dpba_checkpoint_metadata)
from ablation_manifest import load_manifest
from training_report import (
    EvaluationTotals, check_report_paths, invocation_metadata,
    report_paths, utc_now_iso, write_reports,
)
from vit_auto_lr import ViTAutoLR, source_validation_loss
from vit_replay import ViTLRReplay, check_model_provenance, load_replay_plan
from vit_training import ViTOptimizerPhases, ViTTrainingConfig
from util import MovingAvg, AverageMeter, ProgressMeter, accuracy
from privacy import public_metadata, public_path
import numpy as np


from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True


model_names = ["dinov2_vitb14"]
dataset_names = [
    "domainnet",
    "terraincognita",
    "officehome",
    "pacs",
    "vlcs",
    "wilds_fmow",
]
dataset_domains = {
    "domainnet": ("clipart", "infograph", "painting", "quickdraw", "real", "sketch"),
    "terraincognita": ("location_100", "location_38", "location_43", "location_46"),
    "officehome": ("art", "clipart", "product", "real"),
    "pacs": ("art_painting", "cartoon", "photo", "sketch"),
    "vlcs": ("caltech101", "labelme", "sun09", "voc2007"),
    "wilds_fmow": ("region0", "region1", "region2", "region3", "region4", "region5"),
}

parser = argparse.ArgumentParser(description="ERM++ training")
parser.add_argument(
    "-a",
    "--arch",
    metavar="ARCH",
    default="dinov2_vitb14",
    choices=model_names,
    help="model architecture: " + " | ".join(model_names) + " (default: dinov2_vitb14)",
)
parser.add_argument(
    "--dataset", default="domainnet", choices=dataset_names, help="which dataset to use"
)
parser.add_argument(
    "-j",
    "--workers",
    default=32,
    type=int,
    metavar="N",
    help="number of data loading workers (default: 32)",
)
parser.add_argument(
    "--steps", default=None, type=int, metavar="N",
    help="maximum parameter updates (Auto-LR: DomainNet 15000, other benchmarks 5000; otherwise 5000)",
)
parser.add_argument(
    "--linear-steps",
    default=-1,
    type=int,
    metavar="N",
    help="legacy linear-head steps; use --vit-warmup-steps for ViT",
)
parser.add_argument(
    "--sma-start-iter",
    default=None,
    type=int,
    metavar="N",
    help=(
        "absolute parameter update to start averaging "
        "(ViT default: warmup + 100, or 100 without warmup; other models: 100)"
    ),
)
parser.add_argument(
    "--accum-iter",
    default=1,
    type=int,
    metavar="N",
    help="number of steps between updates",
)
parser.add_argument(
    "--start-epoch",
    default=0,
    type=int,
    metavar="N",
    help="manual epoch number (useful on restarts)",
)
parser.add_argument(
    "-b",
    "--batch-size",
    default=32,
    type=int,
    metavar="N",
    help="mini-batch size per source domain (default: 32)",
)
parser.add_argument(
    "--lr",
    "--learning-rate",
    default=5e-5,
    type=float,
    metavar="LR",
    help="initial learning rate",
    dest="lr",
)
parser.add_argument(
    "--wd",
    "--weight-decay",
    default=0.0,
    type=float,
    metavar="W",
    help="weight decay (default: 0.)",
    dest="weight_decay",
)
parser.add_argument(
    "-p",
    "--print-freq",
    default=10,
    type=int,
    metavar="N",
    help="print frequency (default: 10)",
)
parser.add_argument(
    "--eval-path",
    default="",
    type=str,
    metavar="PATH",
    help="path to latest checkpoint (default: none)",
)
parser.add_argument(
    "-e",
    "--evaluate",
    dest="evaluate",
    action="store_true",
    help="evaluate model on validation set",
)
parser.add_argument(
    "--seed", default=None, type=int, help="seed for initializing training. "
)
parser.add_argument(
    "--training_data",
    default=["sketch", "real"],
    type=str,
    nargs="*",
    help="training subsets",
)
parser.add_argument(
    "--validation_data",
    default=None,
    type=str,
    nargs="*",
    help="validation subsets (Auto-LR default: all training source domains)",
)


parser.add_argument(
    "--save_name", default="", type=str, help="name of saved checkpoint"
)
parser.add_argument(
    "--save-dir",
    default="model_checkpoints/",
    type=str,
    help="name of saved checkpoint",
)
parser.add_argument("--freeze-bn", dest="freeze_bn", action="store_true")
parser.add_argument(
    "--save-freq", default=-1, type=int, help="how often to save checkpoints in steps"
)
parser.add_argument(
    "--train-val-split", default=-1, type=float, help="how much to split train val"
)
parser.add_argument(
    "--split-seed", default=42, type=int,
    help="random seed for each source-domain train/validation split (default: 42)",
)
parser.add_argument(
    "--ablation-manifest", type=str, default=None, metavar="PATH",
    help="verify source splits, class order, and target files against an immutable manifest",
)

parser.add_argument(
    "--dinov2-weights",
    default=None,
    type=str,
    metavar="PATH",
    help="DINOv2 ViT-B/14 pretrained checkpoint; defaults to the local checkpoint if present",
)
parser.add_argument(
    "--dvca", action=argparse.BooleanOptionalAction, default=None,
    help="enable training-only DVCA-DG on DINOv2 patch tokens",
)
parser.add_argument("--dvca-hidden-dim", type=int, default=256)
parser.add_argument("--dvca-projection-dim", type=int, default=128)
parser.add_argument("--dvca-pooling", choices=("attention", "avg"), default="attention")
parser.add_argument("--dvca-encoder-layers", type=int, choices=(0, 1), default=1)
parser.add_argument("--dvca-temperature", type=float, default=0.1)
parser.add_argument("--dvca-weight", type=float, default=0.1)
add_dpba_arguments(parser)
add_cifa_arguments(parser)
parser.add_argument(
    "--vit-warmup", action=argparse.BooleanOptionalAction, default=None,
    help="enable/disable ViT classifier warmup (default: enabled)",
)
parser.add_argument(
    "--vit-lars", action=argparse.BooleanOptionalAction, default=None,
    help="use LARS, or momentum SGD when disabled (default: enabled)",
)
parser.add_argument(
    "--vit-optimizer", choices=("lars", "sgd", "adam"), default=None,
    help="explicit ViT optimizer; Adam is available for ablation",
)
parser.add_argument(
    "--vit-feature-mode", choices=("concat", "cls"), default=None,
    help="ViT classifier input: 3840-D ERM++ concat (default) or final 768-D CLS",
)
parser.add_argument(
    "--vit-attention-tuning", action=argparse.BooleanOptionalAction, default=None,
    help="tune attention and head, or the full backbone when disabled (default: enabled)",
)
parser.add_argument(
    "--vit-warmup-steps", type=int, default=None, metavar="N",
    help="ViT classifier-only parameter updates (default: 2500)",
)
parser.add_argument(
    "--vit-warmup-lr", type=float, default=None, metavar="LR",
    help="ViT classifier warmup learning rate (default: 0.1)",
)
parser.add_argument(
    "--vit-auto-lr", action=argparse.BooleanOptionalAction, default=None,
    help="enable/disable source-domain Auto-LR (default: disabled)",
)
parser.add_argument(
    "--vit-replay-plan", type=str, default=None, metavar="PATH",
    help="retrain ViT on full source data using a first-stage Auto-LR plan",
)
parser.add_argument(
    "--vit-val-interval", type=int, default=None, metavar="N",
    help="Auto-LR source validation interval in updates (default: 300)",
)
parser.add_argument(
    "--vit-val-batch-size", type=int, default=None, metavar="N",
    help="Auto-LR batch size per source validation domain (default: 64)",
)
parser.add_argument(
    "--vit-auto-lr-monitor", choices=("loss", "accuracy"), default=None,
    help="Auto-LR source validation metric (default: macro loss); accuracy pools images",
)
parser.add_argument("--sma", dest="sma", action="store_true")
parser.set_defaults(sma=False)
parser.set_defaults(freeze_bn=False)

best_acc1 = 0
best_steps = 0


def resolve_sma_start_iter(vit_config, requested):
    if requested is not None:
        if requested < 1:
            raise ValueError("--sma-start-iter must be a positive update number")
        return requested
    if vit_config is not None and vit_config.warmup:
        return vit_config.warmup_steps + 100
    return 100


def resolve_auto_lr_args(args):
    args.vit_auto_lr = bool(args.vit_auto_lr)
    if args.split_seed < 0:
        raise ValueError("--split-seed must be nonnegative")
    if args.vit_auto_lr:
        args.vit_auto_lr_monitor = args.vit_auto_lr_monitor or "loss"
        if not args.training_data or len(set(args.training_data)) != len(args.training_data):
            raise ValueError("Auto-LR needs distinct source domains in --training_data")
        if args.validation_data is None:
            args.validation_data = list(args.training_data)
        elif len(args.validation_data) != len(args.training_data) or set(
            args.validation_data
        ) != set(args.training_data):
            raise ValueError("Auto-LR --validation_data must list exactly the source domains")
        # Keep domain_losses in the same order as source_domains in the plan.
        args.validation_data = list(args.training_data)
        if args.train_val_split == -1:
            args.train_val_split = 0.8
        if not 0 < args.train_val_split < 1:
            raise ValueError("Auto-LR --train-val-split must be between 0 and 1")
        if args.steps is None:
            if args.dataset == "wilds_fmow":
                raise ValueError("Auto-LR on wilds_fmow requires explicit --steps")
            args.steps = 15000 if args.dataset == "domainnet" else 5000
        args.vit_val_interval = (
            300 if args.vit_val_interval is None else args.vit_val_interval
        )
        args.vit_val_batch_size = (
            64 if args.vit_val_batch_size is None else args.vit_val_batch_size
        )
        if args.vit_val_interval < 1 or args.vit_val_batch_size < 1:
            raise ValueError("Auto-LR validation interval and batch size must be positive")
    else:
        if args.vit_auto_lr_monitor is not None:
            raise ValueError("--vit-auto-lr-monitor requires --vit-auto-lr")
        if args.vit_val_interval is not None or args.vit_val_batch_size is not None:
            raise ValueError("--vit-val-* options require --vit-auto-lr")
        if args.steps is None:
            args.steps = 5000
        if args.validation_data is None:
            args.validation_data = ["painting"]
    return args


def _option_supplied(argv, *names):
    return any(arg == name or arg.startswith(name + "=") for arg in argv for name in names)


def resolve_dvca_config(args, argv):
    names = (
        "--dvca-hidden-dim", "--dvca-projection-dim", "--dvca-pooling",
        "--dvca-encoder-layers", "--dvca-temperature", "--dvca-weight",
    )
    if args.dvca is not True and any(_option_supplied(argv, name) for name in names):
        raise ValueError("DVCA options require --dvca")
    if args.dvca and args.arch != "dinov2_vitb14":
        raise ValueError("--dvca requires --arch dinov2_vitb14")
    config = DVCAConfig(
        enabled=bool(args.dvca), hidden_dim=args.dvca_hidden_dim,
        projection_dim=args.dvca_projection_dim, pooling=args.dvca_pooling,
        encoder_layers=args.dvca_encoder_layers,
        temperature=args.dvca_temperature, weight=args.dvca_weight,
    )
    args.dvca = config.enabled
    return config


def resolve_replay_args(args, plan, argv):
    """Fill replay settings from a plan, rejecting explicit conflicts."""
    if plan["dataset"] not in dataset_names:
        raise ValueError("Replay plan has an unsupported dataset")
    if _option_supplied(argv, "--vit-auto-lr", "--no-vit-auto-lr"):
        raise ValueError("--vit-replay-plan cannot be combined with --vit-auto-lr")
    if args.vit_val_interval is not None or args.vit_val_batch_size is not None:
        raise ValueError("--vit-val-* options are only used by first-stage Auto-LR")
    if args.vit_auto_lr_monitor is not None:
        raise ValueError("--vit-auto-lr-monitor is only used by first-stage Auto-LR")
    if args.eval_path or args.evaluate:
        raise ValueError("Replay creates a new model; --eval-path and --evaluate are unavailable")
    if args.start_epoch != 0:
        raise ValueError("Replay must start at epoch zero")
    if _option_supplied(argv, "--train-val-split") and args.train_val_split != -1:
        raise ValueError("Replay requires full source data: --train-val-split -1")

    config = plan["vit_config"]
    planned_manifest = plan.get("ablation_manifest_sha256")
    if planned_manifest:
        args.ablation_manifest = (
            args.ablation_manifest or plan["ablation_manifest_path"]
        )
    elif args.ablation_manifest is not None:
        raise ValueError("Replay cannot add an ablation manifest absent from stage one")
    dvca = plan.get("dvca_config", DVCAConfig().as_dict())
    bindings = (
        ("arch", "dinov2_vitb14", ("--arch", "-a")),
        ("dataset", plan["dataset"], ("--dataset",)),
        ("training_data", plan["source_domains"], ("--training_data",)),
        ("steps", plan["stop_update"], ("--steps",)),
        ("batch_size", plan["training_batch_size"], ("--batch-size", "-b")),
        ("split_seed", plan.get("split_seed", 42), ("--split-seed",)),
        ("vit_warmup", config["warmup"], ("--vit-warmup", "--no-vit-warmup")),
        ("vit_lars", config["lars"], ("--vit-lars", "--no-vit-lars")),
        ("vit_optimizer", config.get("optimizer"), ("--vit-optimizer",)),
        ("vit_feature_mode", plan.get("feature_mode", "concat"),
         ("--vit-feature-mode",)),
        ("vit_attention_tuning", config["attention_tuning"],
         ("--vit-attention-tuning", "--no-vit-attention-tuning")),
        ("vit_warmup_steps", config["warmup_steps"], ("--vit-warmup-steps",)),
        ("vit_warmup_lr", config["warmup_lr"], ("--vit-warmup-lr",)),
        ("lr", config["finetune_lr"], ("--lr", "--learning-rate")),
        ("weight_decay", config["weight_decay"], ("--wd", "--weight-decay")),
        ("sma", plan["averaging_state"]["enabled"], ("--sma",)),
        ("sma_start_iter", plan["averaging_state"]["start_update"],
         ("--sma-start-iter",)),
        ("dvca", dvca["enabled"], ("--dvca", "--no-dvca")),
        ("dvca_hidden_dim", dvca["hidden_dim"], ("--dvca-hidden-dim",)),
        ("dvca_projection_dim", dvca["projection_dim"], ("--dvca-projection-dim",)),
        ("dvca_pooling", dvca["pooling"], ("--dvca-pooling",)),
        ("dvca_encoder_layers", dvca["encoder_layers"], ("--dvca-encoder-layers",)),
        ("dvca_temperature", dvca["temperature"], ("--dvca-temperature",)),
        ("dvca_weight", dvca["weight"], ("--dvca-weight",)),
    )
    for attr, planned, names in bindings:
        if _option_supplied(argv, *names) and getattr(args, attr) != planned:
            raise ValueError(f"Replay {names[0]} conflicts with the first-stage plan")
        setattr(args, attr, planned)
    resolve_dpba_config(args, argv, plan)
    resolve_cifa_config(args, argv, plan)
    args.vit_auto_lr = False
    args.train_val_split = -1
    args.validation_data = [] if args.validation_data is None else args.validation_data
    unknown_domains = set(args.validation_data) - set(dataset_domains[args.dataset])
    if unknown_domains:
        raise ValueError(
            "Unknown {} target domain(s): {}".format(
                args.dataset, ", ".join(sorted(unknown_domains))
            )
        )
    if len(set(args.validation_data)) != len(args.validation_data) or set(
        args.validation_data
    ) & set(args.training_data):
        raise ValueError("Replay target validation domains must be distinct from source domains")
    if plan["model_provenance"]["weights_sha256"] is None and args.dinov2_weights:
        raise ValueError("Replay plan used Hub weights; omit --dinov2-weights")
    if not args.save_name:
        stem = Path(args.vit_replay_plan).stem
        args.save_name = (stem[8:] if stem.startswith("lr_plan_") else stem) + "_stage2"
    final_path = Path(args.save_dir) / f"checkpoint_{args.save_name}_0.pth.tar"
    periodic_path = Path(args.save_dir) / f"checkpoint_{args.save_name}.pth.tar"
    if final_path.exists() or periodic_path.exists():
        raise ValueError("Replay output checkpoint exists; choose another --save_name")
    return args


if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"


def main():
    started_at_utc = utc_now_iso()
    started_clock = time.perf_counter()
    invocation = invocation_metadata(
        sys.argv, sys.executable, os.getcwd(), os.environ.get("CUDA_VISIBLE_DEVICES")
    )
    args = parser.parse_args()
    replay_plan = replay_sha256 = replay_path = replay_config = None
    if args.vit_replay_plan is not None:
        try:
            replay_plan, replay_sha256, replay_path, replay_config = load_replay_plan(
                args.vit_replay_plan
            )
            resolve_replay_args(args, replay_plan, sys.argv[1:])
        except ValueError as exc:
            parser.error(str(exc))

    eval_checkpoint = None
    if args.eval_path:
        if not os.path.isfile(args.eval_path):
            if args.evaluate:
                parser.error(f"Evaluation checkpoint not found: {args.eval_path}")
        else:
            eval_checkpoint = torch.load(
                args.eval_path, map_location="cpu", weights_only=False
            )
            if eval_checkpoint.get("dpba_config", {}).get("enabled") or eval_checkpoint.get("cifa_config", {}).get("enabled"):
                for attr, value, names in (
                    ("arch", eval_checkpoint.get("arch"), ("--arch", "-a")),
                    ("dataset", eval_checkpoint.get("dataset"), ("--dataset",)),
                ):
                    if _option_supplied(sys.argv[1:], *names) and getattr(args, attr) != value:
                        parser.error(f"Checkpoint {names[0]} conflicts with saved DPBA model")
                    setattr(args, attr, value)
            saved_dvca = eval_checkpoint.get("dvca_config", DVCAConfig().as_dict())
            saved_feature_mode = eval_checkpoint.get("feature_mode", "concat")
            if (_option_supplied(sys.argv[1:], "--vit-feature-mode")
                    and args.vit_feature_mode != saved_feature_mode):
                parser.error("Checkpoint --vit-feature-mode conflicts with saved model")
            args.vit_feature_mode = saved_feature_mode
            try:
                saved_dvca = DVCAConfig(**saved_dvca)
            except (TypeError, ValueError) as exc:
                parser.error(f"Invalid checkpoint DVCA config: {exc}")
            for attr, value, names in (
                ("dvca", saved_dvca.enabled, ("--dvca", "--no-dvca")),
                ("dvca_hidden_dim", saved_dvca.hidden_dim, ("--dvca-hidden-dim",)),
                ("dvca_projection_dim", saved_dvca.projection_dim, ("--dvca-projection-dim",)),
                ("dvca_pooling", saved_dvca.pooling, ("--dvca-pooling",)),
                ("dvca_encoder_layers", saved_dvca.encoder_layers, ("--dvca-encoder-layers",)),
                ("dvca_temperature", saved_dvca.temperature, ("--dvca-temperature",)),
                ("dvca_weight", saved_dvca.weight, ("--dvca-weight",)),
            ):
                if _option_supplied(sys.argv[1:], *names) and getattr(args, attr) != value:
                    parser.error(f"Checkpoint {names[0]} conflicts with saved DVCA config")
                setattr(args, attr, value)

    try:
        dvca_config = resolve_dvca_config(args, sys.argv[1:])
    except ValueError as exc:
        parser.error(str(exc))

    try:
        dpba_config = resolve_dpba_config(args, sys.argv[1:], eval_checkpoint if eval_checkpoint is not None else replay_plan)
        cifa_config = resolve_cifa_config(args, sys.argv[1:], eval_checkpoint if eval_checkpoint is not None else replay_plan)
        causal_enabled = dpba_config.enabled or cifa_config.enabled
        if causal_enabled and args.evaluate and not args.validation_data:
            raise ValueError("DPBA evaluation requires explicit --validation_data")
        if causal_enabled and not args.evaluate:
            if (not args.training_data or len(set(args.training_data)) != len(args.training_data)
                    or any(d not in dataset_domains[args.dataset] for d in args.training_data)):
                raise ValueError("DPBA requires distinct valid source domains")
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))

    vit_options = (
        args.vit_warmup,
        args.vit_lars,
        args.vit_optimizer,
        args.vit_feature_mode,
        args.vit_attention_tuning,
        args.vit_warmup_steps,
        args.vit_warmup_lr,
        args.vit_auto_lr,
        args.vit_replay_plan,
        args.vit_val_interval,
        args.vit_val_batch_size,
        args.vit_auto_lr_monitor,
    )
    if args.arch != "dinov2_vitb14" and any(x is not None for x in vit_options):
        parser.error("--vit-* options require --arch dinov2_vitb14")
    if replay_plan is None:
        try:
            resolve_auto_lr_args(args)
        except ValueError as exc:
            parser.error(str(exc))
    ablation_manifest_sha256 = None
    ablation_manifest_path = None
    if args.ablation_manifest is not None:
        if args.arch != "dinov2_vitb14" or not (args.vit_auto_lr or replay_plan):
            parser.error("--ablation-manifest requires two-stage ViT training")
        try:
            _, ablation_manifest_sha256, ablation_manifest_path = load_manifest(
                args.ablation_manifest
            )
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if (replay_plan is not None and ablation_manifest_sha256
                != replay_plan.get("ablation_manifest_sha256")):
            parser.error("Replay ablation manifest SHA-256 differs from stage one")
        args.ablation_manifest = ablation_manifest_path
    vit_config = None
    if args.arch == "dinov2_vitb14":
        args.vit_feature_mode = args.vit_feature_mode or "concat"
        if args.accum_iter != 1:
            parser.error("DINOv2 ViT-B/14 requires --accum-iter 1")
        if args.linear_steps != -1:
            parser.error("Use --vit-warmup-steps instead of --linear-steps for ViT")
        if args.steps <= 0:
            parser.error("--steps must be positive for ViT")
        try:
            defaults = ViTTrainingConfig()
            vit_config = ViTTrainingConfig(
                warmup=defaults.warmup if args.vit_warmup is None else args.vit_warmup,
                lars=defaults.lars if args.vit_lars is None else args.vit_lars,
                attention_tuning=(
                    defaults.attention_tuning if args.vit_attention_tuning is None
                    else args.vit_attention_tuning
                ),
                warmup_steps=(
                    defaults.warmup_steps
                    if args.vit_warmup_steps is None else args.vit_warmup_steps
                ),
                warmup_lr=(
                    defaults.warmup_lr
                    if args.vit_warmup_lr is None else args.vit_warmup_lr
                ),
                finetune_lr=args.lr,
                weight_decay=args.weight_decay,
                optimizer=args.vit_optimizer,
            )
        except ValueError as exc:
            parser.error(str(exc))
        if replay_plan is not None and vit_config != replay_config:
            parser.error("Replay ViT configuration differs from the first-stage plan")
    try:
        args.sma_start_iter = resolve_sma_start_iter(
            vit_config, args.sma_start_iter
        )
    except ValueError as exc:
        parser.error(str(exc))

    report_files = None
    if (args.vit_auto_lr or replay_plan is not None) and not (args.dpba_build_only or args.cifa_build_only):
        report_files = report_paths(args.save_dir, args.save_name)
        try:
            check_report_paths(report_files)
        except ValueError as exc:
            parser.error(str(exc))
    effective_arguments = vars(args).copy()

    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
        warnings.warn(
            "You have chosen to seed training. "
            "This will turn on the CUDNN deterministic setting, "
            "which can slow down your training considerably! "
            "You may see unexpected behavior when restarting "
            "from checkpoints."
        )

    global best_acc1
    global best_steps

    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.3, 0.3, 0.3, 0.3),
            transforms.RandomGrayscale(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    if dvca_config.enabled:
        train_transform = TwoViewTransform(train_transform)

    val_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    if causal_enabled and args.evaluate:
        train_datasets, test_dataset, num_classes = construct_dpba_evaluation_dataset(
            args, val_transform, eval_checkpoint["class_to_idx"])
    else:
        train_datasets, test_dataset, num_classes = construct_dataset(
            args, train_transform, val_transform)
    if causal_enabled:
        mapping = class_mapping(test_dataset if args.evaluate else train_datasets + test_dataset)
        if replay_plan is not None and mapping != replay_plan["class_to_idx"]:
            raise ValueError("DPBA stage2 class mapping differs from plan")
    if replay_plan is not None:
        if len(train_datasets) != len(args.training_data) or len(test_dataset) != len(args.validation_data):
            raise ValueError("Replay requires one full dataset per source and target domain")
        for dataset in train_datasets:
            if getattr(dataset, "transform", None) is not train_transform:
                raise ValueError("Replay source domains must use the training transform")
        for dataset in test_dataset:
            if getattr(dataset, "transform", None) is not val_transform:
                raise ValueError("Replay target domains must use the validation transform")

    batch_size_list = [args.batch_size] * len(train_datasets)

    train_loader = [
        torch.utils.data.DataLoader(
            train_dataset,
            batch_size=bs,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=(device == "cuda"),
            drop_last=True,
        )
        for bs, train_dataset in zip(batch_size_list, train_datasets)
    ]
    if vit_config is not None and not (args.dpba_build_only or args.cifa_build_only) and not (causal_enabled and args.evaluate) and (
        not train_loader or any(len(loader) == 0 for loader in train_loader)
    ):
        raise ValueError("Each ViT source domain needs at least one full batch")

    source_val_loaders = None
    if args.vit_auto_lr:
        if len(train_datasets) != len(args.training_data) or len(test_dataset) != len(args.training_data):
            raise ValueError("Auto-LR needs one train and validation split per source domain")
        if any(len(dataset) == 0 for dataset in test_dataset):
            raise ValueError("Each Auto-LR source validation domain needs examples")
        source_val_loaders = [
            torch.utils.data.DataLoader(
                dataset,
                batch_size=args.vit_val_batch_size,
                shuffle=False,
                num_workers=args.workers,
                pin_memory=(device == "cuda"),
            )
            for dataset in test_dataset
        ]
        print("Auto-LR source domains: {}".format(args.training_data))
        print("Auto-LR split: {}, max updates: {}, interval: {}, validation batch size: {}".format(
            args.train_val_split, args.steps, args.vit_val_interval,
            args.vit_val_batch_size,
        ))

    val_loader = None
    target_val_loaders = None
    if replay_plan is not None:
        if any(len(dataset) == 0 for dataset in test_dataset):
            raise ValueError("Each replay target domain needs examples")
        target_val_loaders = {
            domain: torch.utils.data.DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.workers,
                pin_memory=(device == "cuda"),
                drop_last=False,
            )
            for domain, dataset in zip(args.validation_data, test_dataset)
        }
    elif test_dataset:
        val_loader = torch.utils.data.DataLoader(
            torch.utils.data.ConcatDataset(test_dataset),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.workers,
            pin_memory=(device == "cuda"),
            drop_last=False,
        )

    # create model
    print("=> creating model '{}'".format(args.arch))
    model_provenance = None
    if args.arch == "dinov2_vitb14":
        dvca_kwargs = {"dvca_config": dvca_config} if dvca_config.enabled else {}
        if args.vit_feature_mode != "concat":
            dvca_kwargs["feature_mode"] = args.vit_feature_mode
        if replay_plan is not None:
            planned_source = replay_plan["model_provenance"]
            if planned_source["weights_sha256"] is None:
                model, model_provenance = create_dinov2_classifier(
                    num_classes, force_hub=True, **dvca_kwargs
                )
            else:
                model, model_provenance = create_dinov2_classifier(
                    num_classes,
                    weights_path=args.dinov2_weights or planned_source["weights"],
                    **dvca_kwargs,
                )
            check_model_provenance(planned_source, model_provenance)
        else:
            model, model_provenance = create_dinov2_classifier(
                num_classes, weights_path=args.dinov2_weights, **dvca_kwargs
            )
        print("DINOv2 provenance: {}".format(model_provenance))
    else:
        raise RuntimeError("Invalid architechture specified")

    dpba_directory = cifa_directory = None
    pending_heads = []
    for name, config, builder, restore, check, install in (
        ("dpba", dpba_config, build_dpba_dictionary, restore_dpba_head, check_rebuilt_dictionary, install_dpba),
        ("cifa", cifa_config, build_cifa_dictionary, restore_cifa_head, check_cifa_rebuilt, install_cifa),
    ):
        if not config.enabled:
            continue
        if args.evaluate:
            restore(model, eval_checkpoint, config)
            continue
        model.to(device)
        directory = Path(args.save_dir) / (name + "_" + (args.save_name or "run"))
        dictionary, metadata = builder(
            train_datasets, args.training_data, model, config, model_provenance, args.dataset,
            "stage2" if replay_plan is not None else "stage1", directory,
            getattr(args, name + "_build_batch_size"), device, args.split_seed, args.train_val_split)
        if replay_plan is not None:
            check(replay_plan[name + "_metadata"], metadata)
        pending_heads.append((install, config, dictionary, metadata))
        if name == "dpba": dpba_directory = directory
        else: cifa_directory = directory
        print(name.upper() + " dictionary: " + public_path(directory))
    # Both dictionaries must observe the original pretrained backbone.
    for install, config, dictionary, metadata in pending_heads:
        install(model, config, dictionary, metadata)
    if args.dpba_build_only or args.cifa_build_only:
        print("Dictionary build completed; training not started")
        return

    if model_provenance is not None:
        model.provenance = model_provenance

    print(model)
    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    params = sum([np.prod(p.size()) for p in model_parameters])
    print("Num params:{}".format(params))

    model = torch.nn.DataParallel(model).to(device)

    criterion = nn.CrossEntropyLoss().to(device)

    vit_phases = None
    if vit_config is not None:
        vit_phases = ViTOptimizerPhases(model, vit_config)
        optimizer = vit_phases.optimizer
        linear_optimizer = None
        print("ViT training config: {}".format(vit_config.as_dict()))
        print("ViT phase at update 1: {}".format(vit_phases.phase))
    else:
        backbone_parameters = model.parameters()

        optimizer = torch.optim.Adam(
            backbone_parameters, args.lr, weight_decay=args.weight_decay
        )
        linear_parameters = [p for n, p in model.named_parameters() if "fc" in n]
        linear_optimizer = torch.optim.Adam(
            linear_parameters, args.lr, weight_decay=args.weight_decay
        )

    # Load model for eval
    if eval_checkpoint is not None:
        print("=> loading checkpoint '{}'".format(public_path(args.eval_path)))
        model.load_state_dict(eval_checkpoint["state_dict"])
        print("=> loaded checkpoint '{}' (epoch {})".format(
            public_path(args.eval_path), eval_checkpoint["epoch"]
        ))
    elif args.eval_path:
        print("=> no checkpoint found at '{}'".format(public_path(args.eval_path)))

    cudnn.benchmark = True

    model = MovingAvg(model, args.sma, args.sma_start_iter)
    print("MPA state: {}".format(model.checkpoint_metadata()))
    auto_lr = (
        ViTAutoLR(vit_config, args.steps, args.vit_val_interval,
                  monitor=args.vit_auto_lr_monitor)
        if args.vit_auto_lr else None
    )
    replay = (
        ViTLRReplay(replay_plan, replay_path, replay_sha256)
        if replay_plan is not None else None
    )
    setup_seconds = time.perf_counter() - started_clock
    report_state = (
        {"validation_history": [], "last_update_used": None}
        if report_files is not None else None
    )

    steps = 0
    if args.evaluate:
        validate(val_loader, model, criterion, args, steps)
        return

    epoch = 0
    save_iterate = 0

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    training_start = time.perf_counter()
    while True:
        if (auto_lr is not None and auto_lr.stop_reason is not None) or (
            vit_phases is not None and steps >= args.steps
        ) or (
            vit_phases is None and steps > args.steps
        ):
            break

        steps, save_iterate = train(
            train_loader,
            val_loader,
            model,
            criterion,
            optimizer,
            linear_optimizer,
            epoch,
            args,
            steps,
            save_iterate,
            vit_phases=vit_phases,
            auto_lr=auto_lr,
            replay=replay,
            source_val_loaders=source_val_loaders,
            report_state=report_state,
        )
        epoch = epoch + 1
    training_seconds = time.perf_counter() - training_start

    target_evaluation = None
    final_evaluation = None
    if replay is not None:
        is_best = False
        if target_val_loaders:
            target_evaluation, final_evaluation = evaluate_target_domains(
                target_val_loaders, model, criterion, args, steps
            )
    elif auto_lr is None:
        acc1 = validate(val_loader, model, criterion, args, steps)
        is_best = acc1 > best_acc1
        best_acc1 = max(acc1, best_acc1)
        if is_best:
            best_steps = steps
            print("Best acc steps: {}".format(best_steps))
    else:
        is_best = False
        _, _, metrics = source_validation_loss(
            source_val_loaders, model.network_sma, criterion, device,
            return_metrics=True,
        )
        final_evaluation = {
            "kind": "final",
            "update": steps,
            "phase": vit_phases.phase,
            "used_for_scheduler": False,
            "per_domain": dict(zip(args.training_data, metrics["per_domain"])),
            "overall": metrics["overall"],
        }
        report_state["validation_history"].append(final_evaluation)

    save_name = "{}_{}".format(args.save_name, save_iterate)
    save_checkpoint(
        checkpoint_state(
            epoch, args, model, optimizer, vit_phases, auto_lr,
            replay, target_evaluation,
        ),
        is_best,
        save_name=save_name,
        save_dir=args.save_dir,
        args=args,
    )
    plan_output_path = None
    if auto_lr is not None:
        plan = auto_lr.metadata()
        plan.update({
            "format_version": 6 if cifa_config.enabled else 5 if dpba_config.enabled else (2 if dvca_config.enabled else 1),
            "dataset": args.dataset,
            "source_domains": list(args.training_data),
            "train_fraction": args.train_val_split,
            "split_seed": args.split_seed,
            "training_seed": args.seed,
            "training_batch_size": args.batch_size,
            "validation_batch_size": args.vit_val_batch_size,
            "model_provenance": model_provenance,
            "feature_mode": args.vit_feature_mode,
            "ablation_manifest_path": public_path(ablation_manifest_path) if ablation_manifest_path else None,
            "ablation_manifest_sha256": ablation_manifest_sha256,
            "vit_config": vit_config.as_dict(),
            "averaging_state": model.checkpoint_metadata(),
        })
        if dpba_config.enabled:
            plan.update(dpba_checkpoint_metadata(model))
        if cifa_config.enabled:
            plan.update(cifa_checkpoint_metadata(model))
        if dvca_config.enabled or causal_enabled:
            plan["dvca_config"] = dvca_config.as_dict()
        filename = "lr_plan_{}.json".format(args.save_name) if args.save_name else "lr_plan.json"
        plan_output_path = os.path.join(args.save_dir, filename)
        with open(plan_output_path, "w", encoding="utf-8") as stream:
            json.dump(plan, stream, indent=2, ensure_ascii=False, allow_nan=False)
        print("Auto-LR stopped at update {}: {}".format(
            auto_lr.stop_update, auto_lr.stop_reason
        ))
    if replay is not None:
        print("ViT replay completed {} updates from {}".format(steps, public_path(replay_path)))

    if report_files is not None:
        controller = auto_lr.metadata() if auto_lr is not None else replay.metadata()
        report = {
            "schema_version": 2,
            "status": "completed",
            "run_name": args.save_name or None,
            "mode": "stage1_auto_lr" if auto_lr is not None else "stage2_replay",
            "invocation": invocation,
            "effective_arguments": effective_arguments,
            "started_at_utc": started_at_utc,
            "report_created_at_utc": utc_now_iso(),
            "data": {
                "dataset": args.dataset,
                "arch": args.arch,
                "num_classes": num_classes,
                "source_domains": list(args.training_data),
                "evaluation_domains": list(args.validation_data),
                "train_samples_by_domain": dict(zip(
                    args.training_data, (len(dataset) for dataset in train_datasets)
                )),
                "evaluation_samples_by_domain": dict(zip(
                    args.validation_data, (len(dataset) for dataset in test_dataset)
                )),
                "train_val_split": args.train_val_split,
                "ablation_manifest_path": ablation_manifest_path,
                "ablation_manifest_sha256": ablation_manifest_sha256,
            },
            "training": {
                "completed_updates": steps,
                "effective_step_cap": args.steps,
                "stop_reason": (
                    auto_lr.stop_reason if auto_lr is not None else "replay_complete"
                ),
                "epoch_loop_passes": epoch,
                "phase": vit_phases.phase,
                "optimizer": type(vit_phases.optimizer).__name__,
                "training_batch_size_per_source": args.batch_size,
                "source_validation_batch_size": (
                    args.vit_val_batch_size if auto_lr is not None else None
                ),
            },
            "learning_rates": {
                "initial": (
                    vit_config.warmup_lr if vit_config.warmup
                    else vit_config.finetune_lr
                ),
                "last_update_used": report_state["last_update_used"],
                "after_last_schedule": [
                    float(group["lr"]) for group in vit_phases.optimizer.param_groups
                ],
                "events": (
                    controller["lr_events"] if auto_lr is not None
                    else controller["applied_events"]
                ),
            },
            "validation_history": report_state["validation_history"],
            "final_evaluation": final_evaluation,
            "timing": {
                "setup_seconds": setup_seconds,
                "training_loop_seconds": training_seconds,
                "total_until_report_creation_seconds": time.perf_counter() - started_clock,
                "gpu_peak_allocated_bytes_after_setup": (
                    torch.cuda.max_memory_allocated() if device == "cuda" else None
                ),
                "gpu_peak_reserved_bytes_after_setup": (
                    torch.cuda.max_memory_reserved() if device == "cuda" else None
                ),
            },
            "model": {
                "provenance": model_provenance,
                "averaging_state": model.checkpoint_metadata(),
                "vit_config": vit_config.as_dict(),
                "feature_mode": args.vit_feature_mode,
                "dvca_config": dvca_config.as_dict(),
                "replay_plan_path": replay_path,
                "replay_plan_sha256": replay_sha256,
            },
            "artifacts": {
                "final_checkpoint": os.path.join(
                    args.save_dir, "checkpoint_" + save_name + ".pth.tar"
                ),
                "first_stage_plan": plan_output_path or replay_path,
                "report_json": str(report_files[0]),
                "report_markdown": str(report_files[1]),
            },
        }
        if cifa_config.enabled:
            report["model"].update(cifa_checkpoint_metadata(model))
            report["model"]["cifa_last_metrics"] = getattr(args, "cifa_last_metrics", {})
            report["artifacts"]["cifa_dictionary_directory"] = str(cifa_directory)
        if dpba_config.enabled:
            report["model"].update(dpba_checkpoint_metadata(model))
            report["artifacts"]["dpba_dictionary_directory"] = str(dpba_directory)
        write_reports(report, report_files)


def evaluate_target_domains(loaders, model, criterion, args, steps):
    """Evaluate the final replay model independently on every target domain."""
    result = {"domains": list(loaders), "per_domain": {}}
    report_result = {"domains": list(loaders), "per_domain": {}}
    for domain, loader in loaders.items():
        metrics = validate(loader, model, criterion, args, steps, return_metrics=True)
        accuracy_top1 = metrics["acc1_percent"]
        result["per_domain"][domain] = {"accuracy_top1": accuracy_top1}
        report_result["per_domain"][domain] = {"update": steps, **metrics}
        print("Target domain {}: Acc@1 {:.4f}".format(domain, accuracy_top1))
    if len(loaders) == 1:
        result["accuracy_top1"] = next(iter(result["per_domain"].values()))[
            "accuracy_top1"
        ]
    return result, report_result


def train(
    train_loader,
    val_loader,
    model,
    criterion,
    optimizer,
    linear_optimizer,
    epoch,
    args,
    steps,
    save_iterate,
    vit_phases=None,
    auto_lr=None,
    replay=None,
    source_val_loaders=None,
    report_state=None,
):
    global best_acc1
    global best_steps
    batch_time = AverageMeter("Time", ":6.3f")
    data_time = AverageMeter("Data", ":6.3f")
    losses = AverageMeter("Loss", ":.4e")
    dvca_ce = AverageMeter("CE", ":.4e") if args.dvca else None
    dvca_supcon = AverageMeter("SupCon", ":.4e") if args.dvca else None

    top1 = AverageMeter("Acc@1", ":6.2f")
    top5 = AverageMeter("Acc@5", ":6.2f")

    # switch to train mode
    model.network.train()
    model.network_sma.train()

    train_loader_epoch = train_loader.copy()

    train_loader_main_idx = np.argmax([len(d) for d in train_loader_epoch])
    train_loader_main = train_loader_epoch.pop(train_loader_main_idx)

    aux_iter_list = [iter(aux_loader) for aux_loader in train_loader_epoch]
    end = time.time()

    meters = [batch_time, data_time, losses, top1, top5]
    if args.dvca:
        meters.extend((dvca_ce, dvca_supcon))
    progress = ProgressMeter(
        len(train_loader_main),
        meters,
        prefix="Epoch: [{}]".format(epoch),
    )

    for i, (images, target) in enumerate(train_loader_main):
        if vit_phases is not None:
            if steps >= args.steps:
                return steps, save_iterate
            update = steps + 1
            previous_phase = vit_phases.phase
            selected_optimizer = vit_phases.prepare_update(update)
            if vit_phases.phase != previous_phase:
                set_dpba_phase(model.network_sma, vit_phases.phase)
                set_cifa_phase(model.network_sma, vit_phases.phase)
                print("ViT phase at update {}: {}".format(update, vit_phases.phase))
            if auto_lr is not None:
                auto_lr.prepare_update(update, vit_phases)
            if replay is not None:
                replay.apply_before_update(update, selected_optimizer)
            if report_state is not None:
                report_state["last_update_used"] = {
                    "step": update,
                    "phase": vit_phases.phase,
                    "optimizer": type(selected_optimizer).__name__,
                    "group_lrs": [
                        float(group["lr"]) for group in selected_optimizer.param_groups
                    ],
                }
        else:
            if steps > args.steps:
                return steps, save_iterate
            if steps > args.linear_steps:
                selected_optimizer = optimizer
            else:
                selected_optimizer = linear_optimizer
            steps = steps + 1
        # measure data loading time
        aux_images_list = []
        aux_target_list = []
        for idx, aux_iter in enumerate(aux_iter_list):
            try:
                aux_images, aux_target = next(aux_iter)
            except StopIteration:
                aux_iter_list[idx] = iter(train_loader_epoch[idx])
                aux_images, aux_target = next(aux_iter_list[idx])
            aux_images_list.append(aux_images)
            aux_target_list.append(aux_target)

        images = images.to(device, non_blocking=True)
        for idx in range(len(aux_iter_list)):
            aux_images_list[idx] = aux_images_list[idx].to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        for idx in range(len(aux_iter_list)):
            aux_target_list[idx] = aux_target_list[idx].to(device, non_blocking=True)

        images = torch.concat([images] + aux_images_list, dim=0)
        target = torch.concat([target] + aux_target_list)
        dvca_labels = None
        if args.dvca:
            if images.ndim != 5 or images.shape[1] != 2:
                raise ValueError("DVCA training requires images [N,2,C,H,W]")
            dvca_labels = target
            images = images.flatten(0, 1)
            target = target.repeat_interleave(2)

        data_time.update(time.time() - end)

        # compute output
        use_dvca_loss = (
            args.dvca and dvca_labels is not None and args.dvca_weight > 0
            and vit_phases is not None and vit_phases.phase == "finetune"
        )
        diagnose_cifa = (getattr(args, "cifa", False) and vit_phases is not None
                         and vit_phases.phase == "finetune"
                         and (update % args.print_freq == 0 or update == args.steps))
        if diagnose_cifa:
            auxiliary = model.network(images, return_aux=use_dvca_loss, return_cifa_diagnostics=True)
            output = auxiliary["logits"]
        elif use_dvca_loss:
            auxiliary = model.network(images, return_aux=True)
            output = auxiliary["logits"]
        else:
            output = model.network(images)
        ce_loss = criterion(output, target)
        loss = ce_loss
        if args.dvca:
            contrastive_loss = (
                supervised_contrastive_loss(
                    auxiliary["embedding"].reshape(
                        dvca_labels.shape[0], 2, -1
                    ),
                    dvca_labels,
                    temperature=args.dvca_temperature,
                ) if use_dvca_loss else None
            )
            if contrastive_loss is not None:
                loss = loss + args.dvca_weight * contrastive_loss
            dvca_ce.update(ce_loss.item(), images.size(0))
            dvca_supcon.update(
                contrastive_loss.item() if contrastive_loss is not None else 0.0,
                images.size(0),
            )
        # measure accuracy and record loss
        max_k = 5
        acc1, acc5 = accuracy(output, target, topk=(1, max_k))
        losses.update(loss.item(), images.size(0))
        top1.update(acc1[0], images.size(0))
        top5.update(acc5[0], images.size(0))

        # Compute gradients and update the active optimizer.
        loss = loss / args.accum_iter

        loss.backward()
        if getattr(args, "cifa", False) and locals().get("diagnose_cifa", False):
            metrics = {k: (v.detach().mean(0).cpu().tolist() if k == "bank_usage" else v.detach().mean().item())
                       for k, v in auxiliary["cifa_diagnostics"].items()}
            head = model.network.module.cifa_head
            metrics["gradient_norm"] = sum(p.grad.detach().float().square().sum().item()
                                             for p in head.parameters() if p.grad is not None) ** .5
            metrics["update"] = update
            args.cifa_last_metrics = metrics
            print("CIFA diagnostics: " + json.dumps(metrics, allow_nan=False))

        if vit_phases is not None:
            selected_optimizer.step()
            selected_optimizer.zero_grad(set_to_none=True)
            vit_phases.finish_update(update)
            steps = update
            model.update_sma()
            if auto_lr is not None:
                auto_lr.finish_update(update, vit_phases.phase)
            if replay is not None:
                replay.finish_update(update)
            if args.sma and model.sma_count == 1:
                print("MPA first sample after update {}".format(update))
        elif ((i + 1) % args.accum_iter == 0) or (i + 1 == len(train_loader_main)):
            selected_optimizer.step()
            selected_optimizer.zero_grad()
            model.update_sma()
        if not args.freeze_bn and vit_phases is None:
            model.network_sma(images)

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            progress.display(i)

        if auto_lr is not None and auto_lr.should_validate(steps, vit_phases.phase):
            val_loss, domain_losses, metrics = source_validation_loss(
                source_val_loaders, model.network_sma, criterion, device,
                return_metrics=True,
            )
            scheduler_metric = (
                metrics["overall"]["acc1_percent"]
                if auto_lr.monitor == "accuracy" else val_loss
            )
            decayed = auto_lr.observe(
                steps, scheduler_metric, vit_phases.optimizer, domain_losses
            )
            if report_state is not None:
                report_state["validation_history"].append({
                    "kind": "periodic",
                    "update": steps,
                    "phase": vit_phases.phase,
                    "used_for_scheduler": True,
                    "scheduler_loss": val_loss,
                    "scheduler_monitor": auto_lr.monitor,
                    "scheduler_metric": scheduler_metric,
                    "domain_scheduler_losses": dict(zip(
                        args.training_data, domain_losses
                    )),
                    "per_domain": dict(zip(
                        args.training_data, metrics["per_domain"]
                    )),
                    "overall": metrics["overall"],
                    "lr_before": auto_lr.validation_history[-1]["lr_before"],
                    "lr_after": auto_lr.validation_history[-1]["lr_after"],
                    "decayed": decayed,
                })
            print("Auto-LR update {}: {}={:.6f}, loss={:.6f}, domain_losses={}, lr={}, decayed={}".format(
                steps, auto_lr.monitor, scheduler_metric, val_loss, domain_losses,
                vit_phases.optimizer.param_groups[0]["lr"], decayed,
            ))

        if args.save_freq > 0 and (steps % args.save_freq == 0):
            if auto_lr is not None or replay is not None:
                save_checkpoint(
                    checkpoint_state(
                        epoch, args, model, optimizer, vit_phases, auto_lr, replay
                    ),
                    False,
                    save_name=args.save_name,
                    save_dir=args.save_dir,
                    args=args,
                )
            else:
                # Existing fixed-step path selects its best checkpoint by accuracy.
                acc1 = validate(val_loader, model, criterion, args, steps)
                model.network.train()
                model.network_sma.train()
                is_best = acc1 > best_acc1
                best_acc1 = max(acc1, best_acc1)
                if is_best:
                    best_steps = steps
                    print("Best acc steps: {}".format(best_steps))
                    save_checkpoint(
                        checkpoint_state(
                            epoch, args, model, optimizer, vit_phases, auto_lr
                        ),
                        is_best,
                        save_name=args.save_name,
                        save_dir=args.save_dir,
                        args=args,
                    )

        if auto_lr is not None and auto_lr.stop_reason is not None:
            return steps, save_iterate


    return steps, save_iterate


@torch.no_grad()
def validate(val_loader, model, criterion, args, steps, return_metrics=False):
    batch_time = AverageMeter("Time", ":6.3f")
    losses = AverageMeter("Loss", ":.4e")

    top1 = AverageMeter("Acc@1", ":6.2f")
    top5 = AverageMeter("Acc@5", ":6.2f")
    totals = EvaluationTotals() if return_metrics else None
    progress = ProgressMeter(
        len(val_loader), [batch_time, losses, top1, top5], prefix="Test: "
    )

    # switch to evaluate mode
    model.network.eval()
    model.network_sma.eval()
    end = time.time()
    for i, (images, target) in enumerate(val_loader):
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        # compute output
        output = model.network_sma(images)
        loss = criterion(output, target)

        # measure accuracy and record loss
        max_k = 5
        acc1, acc5 = accuracy(output, target, topk=(1, max_k))

        losses.update(loss.item(), images.size(0))

        top1.update(acc1[0], images.size(0))
        top5.update(acc5[0], images.size(0))
        if totals is not None:
            totals.update(output, target, loss.item())

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            progress.display(i)

    progress.display_summary()

    return totals.as_dict() if totals is not None else top1.avg


def checkpoint_state(
    epoch, args, model, optimizer, vit_phases, auto_lr,
    replay=None, target_evaluation=None,
):
    state = {
        "epoch": epoch,
        "arch": args.arch,
        "state_dict": model.network_sma.state_dict(),
        "best_acc1": best_acc1,
        "optimizer": (
            vit_phases.optimizer if vit_phases is not None else optimizer
        ).state_dict(),
        "model_provenance": getattr(model.network.module, "provenance", None),
        "training_state": (
            vit_phases.checkpoint_metadata() if vit_phases is not None else None
        ),
        "averaging_state": model.checkpoint_metadata(),
        "auto_lr_state": auto_lr.metadata() if auto_lr is not None else None,
        "replay_state": replay.metadata() if replay is not None else None,
        "target_evaluation": target_evaluation,
        "feature_mode": getattr(args, "vit_feature_mode", "concat"),
    }
    state.update(dpba_checkpoint_metadata(model))
    state.update(cifa_checkpoint_metadata(model))
    if args.dvca:
        state["dvca_config"] = model.network.module.dvca_config.as_dict()
    return state


def save_checkpoint(state, is_best, save_name, save_dir, args=None):
    os.makedirs(save_dir, exist_ok=True)
    filename = os.path.join(save_dir, "checkpoint_" + str(save_name) + ".pth.tar")
    torch.save(public_metadata(state), filename)
    if is_best:
        best_filename = os.path.join(
            save_dir, "model_best_" + str(args.save_name) + ".pth.tar"
        )
        shutil.copyfile(filename, best_filename)


if __name__ == "__main__":
    main()
