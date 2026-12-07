"""Measure synthetic CIFA finetuning updates; this is not an accuracy experiment.

The synthetic dictionary exercises the model/optimizer/MPA memory path only.
Real source dictionary construction is measured by --cifa-build-only instead.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch import nn

from models.cifa import CIFAConfig, install_cifa
from models.dpba import DPBAConfig, install_dpba
from models.dvca import DVCAConfig, supervised_contrastive_loss
from models.dinov2_classifier import create_dinov2_classifier
from util import MovingAvg
from vit_training import ViTOptimizerPhases, ViTTrainingConfig
from privacy import public_metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, required=True, help="images per source domain")
    parser.add_argument("--sources", type=int, default=3)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--feature-mode", choices=("cls", "concat"), default="cls")
    parser.add_argument("--optimizer", choices=("adam", "lars", "sgd"), default="adam")
    parser.add_argument("--dpba", action="store_true", help="include the DLCG domain-prototype residual")
    parser.add_argument("--dpba-hidden-dim", type=int, default=256)
    parser.add_argument("--dpba-strength", type=float, default=1.)
    parser.add_argument("--dvca", action="store_true")
    parser.add_argument("--dvca-weight", type=float, default=.1)
    parser.add_argument("--cifa-hidden-dim", type=int, default=256)
    parser.add_argument("--cifa-strength", type=float, default=1.)
    parser.add_argument("--cifa-control", choices=("full", "local_only", "learned_bank"), default="full")
    parser.add_argument("--cifa-dictionary-mode", choices=("kmeans_sample", "kmeans_mean", "random_sample"), default="kmeans_sample")
    parser.add_argument("--cifa-num-clusters", type=int, default=24)
    parser.add_argument("--cifa-num-heads", type=int, default=8)
    parser.add_argument("--no-cifa", action="store_true", help="measure the matching baseline")
    parser.add_argument("--num-classes", type=int, default=7)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--device", choices=("cuda", "cpu", "mps"), default="cuda")
    parser.add_argument("--local-source", help="optional extracted pinned DINOv2 source for offline probing")
    args = parser.parse_args(argv)
    if min(args.batch_size, args.sources, args.num_classes, args.updates) < 1:
        parser.error("batch size, source/class counts and updates must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; select --device cpu or mps for a smoke only")
    torch.manual_seed(42)
    dvca = DVCAConfig(enabled=args.dvca, weight=args.dvca_weight)
    config = CIFAConfig(dictionary_mode=args.cifa_dictionary_mode, enabled=not args.no_cifa, hidden_dim=args.cifa_hidden_dim,
                        strength=args.cifa_strength, control=args.cifa_control, num_clusters=args.cifa_num_clusters, num_heads=args.cifa_num_heads)
    if args.local_source:
        # Only this probe selects a local source; production training stays pinned.
        from unittest.mock import patch
        hub_load = torch.hub.load
        def local_load(_repo, entrypoint, **kwargs):
            kwargs.pop("skip_validation", None)
            return hub_load(args.local_source, entrypoint, source="local", **kwargs)
        with patch.object(torch.hub, "load", side_effect=local_load):
            network, provenance = create_dinov2_classifier(args.num_classes, weights_path=args.weights, dvca_config=dvca, feature_mode=args.feature_mode)
    else:
        network, provenance = create_dinov2_classifier(args.num_classes, weights_path=args.weights, dvca_config=dvca, feature_mode=args.feature_mode)
    dpba = DPBAConfig(enabled=args.dpba, hidden_dim=args.dpba_hidden_dim, strength=args.dpba_strength)
    if dpba.enabled:
        install_dpba(network, dpba, dict(
            prototypes=torch.randn(args.sources, network.classifier.in_features),
            priors=torch.full((args.sources,), 1.0 / args.sources),
            counts=torch.ones(args.sources, dtype=torch.int64),
        ), {"synthetic_smoke_only": True})
    if config.enabled:
        k = config.num_clusters
        dictionary = dict(representatives=torch.randn(k, 768), cluster_counts=(torch.empty(0, dtype=torch.int64) if config.dictionary_mode == "random_sample" else torch.ones(k, dtype=torch.int64)), representative_indices=(torch.empty(0, dtype=torch.int64) if config.dictionary_mode == "kmeans_mean" else torch.arange(k)))
        install_cifa(network, config, dictionary, {"synthetic_smoke_only": True})
    network = nn.DataParallel(network).to(args.device)
    phases = ViTOptimizerPhases(network, ViTTrainingConfig(warmup=False, optimizer=args.optimizer))
    average = MovingAvg(network, ema=True, sma_start_iter=1)
    count = args.sources * args.batch_size
    labels = torch.arange(count, device=args.device) % args.num_classes
    if dvca.enabled:
        labels = labels.repeat_interleave(2)
    images = torch.randn(len(labels), 3, 224, 224, device=args.device)
    cuda_devices = list(network.device_ids) if args.device == "cuda" else []
    if args.device == "cuda":
        for device in cuda_devices:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for update in range(1, args.updates + 1):
        optimizer = phases.prepare_update(update)
        optimizer.zero_grad(set_to_none=True)
        if dvca.enabled and dvca.weight > 0:
            auxiliary = network(images, return_aux=True)
            loss = nn.functional.cross_entropy(auxiliary["logits"], labels)
            loss = loss + dvca.weight * supervised_contrastive_loss(auxiliary["embedding"].reshape(count, 2, -1), labels[::2], dvca.temperature)
        else:
            loss = nn.functional.cross_entropy(network(images), labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite synthetic probe loss")
        loss.backward()
        optimizer.step()
        phases.finish_update(update)
        average.update_sma()
    if args.device == "cuda":
        for device in cuda_devices:
            torch.cuda.synchronize(device)
    elif args.device == "mps":
        torch.mps.synchronize()
    training_seconds = time.perf_counter() - started
    training_peak_allocated = torch.cuda.max_memory_allocated() if args.device == "cuda" else None
    training_peak_reserved = torch.cuda.max_memory_reserved() if args.device == "cuda" else None
    training_peak_by_gpu = {
        str(device): {"allocated_bytes": torch.cuda.max_memory_allocated(device),
                      "reserved_bytes": torch.cuda.max_memory_reserved(device)}
        for device in cuda_devices
    }
    average.network_sma.eval()
    inference_images = images[:count]
    if args.device == "cuda": torch.cuda.synchronize()
    elif args.device == "mps": torch.mps.synchronize()
    inference_start = time.perf_counter()
    with torch.no_grad():
        for _ in range(args.updates):
            prediction = average.network_sma(inference_images)
    if args.device == "cuda": torch.cuda.synchronize()
    elif args.device == "mps": torch.mps.synchronize()
    inference_seconds = (time.perf_counter() - inference_start) / args.updates
    def tensor_bytes(value):
        if isinstance(value, torch.Tensor): return value.numel() * value.element_size()
        if isinstance(value, dict): return sum(tensor_bytes(v) for v in value.values())
        if isinstance(value, (list, tuple)): return sum(tensor_bytes(v) for v in value)
        return 0
    result = {
        "kind": "synthetic_smoke_only", "device": args.device,
        "dpba": dpba.as_dict(), "cifa": config.as_dict(), "dvca": dvca.as_dict(), "feature_mode": args.feature_mode,
        "optimizer": args.optimizer, "images_per_update": len(images), "updates": args.updates,
        "seconds_per_update": training_seconds / args.updates,
        "inference_seconds_per_batch": inference_seconds, "inference_images_per_batch": count,
        "model_state_tensor_bytes": tensor_bytes(network.state_dict()),
        "optimizer_state_tensor_bytes": tensor_bytes(optimizer.state_dict()),
        "last_synthetic_ce_plus_aux": float(loss.detach()),
        "peak_allocated_bytes": training_peak_allocated,
        "peak_reserved_bytes": training_peak_reserved,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "training_peak_by_logical_gpu": training_peak_by_gpu,
        "provenance": provenance, "source_override": args.local_source,
    }
    print(json.dumps(public_metadata(result), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
