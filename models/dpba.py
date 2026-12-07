from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import random

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class DPBAConfig:
    enabled: bool = False
    dictionary_mode: str = "domain"
    adjustment: str = "statistic"
    hidden_dim: int = 256
    prior: str = "empirical"
    strength: float = 1.0
    control: str = "domain"
    seed: int = 0
    norm_eps: float = 1e-6
    dictionary_encoder: str = "frozen_pretrained_dinov2"
    dictionary_update: str = "none"
    dictionary_transform: str = "rgb_resize224_imagenet_v1"
    placement: str = "classifier_feature_residual_v1"
    output_init: str = "zero"
    start_phase: str = "finetune"

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("DPBA enabled must be boolean")
        if type(self.hidden_dim) is not int or self.hidden_dim < 1:
            raise ValueError("DPBA hidden_dim must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("DPBA seed must be nonnegative")
        if type(self.strength) not in (float, int) or not math.isfinite(self.strength) or self.strength < 0:
            raise ValueError("DPBA strength must be finite and nonnegative")
        if self.prior not in ("empirical", "uniform"):
            raise ValueError("DPBA prior must be empirical or uniform")
        if self.control not in ("domain", "adapter_only", "free_condition", "random_partition"):
            raise ValueError("Unsupported DPBA control")
        defaults = getattr(self, "fixed_fields", DPBA_FIXED_FIELDS)
        for name, value in defaults.items():
            if getattr(self, name) != value:
                raise ValueError(f"Unsupported DPBA {name}: {getattr(self, name)}")

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) != set(cls.__dataclass_fields__):
            raise ValueError("DPBA requires complete config metadata")
        return cls(**value)


DPBA_FIXED_FIELDS = {
    "dictionary_mode": "domain", "adjustment": "statistic", "norm_eps": 1e-6,
    "dictionary_encoder": "frozen_pretrained_dinov2", "dictionary_update": "none",
    "dictionary_transform": "rgb_resize224_imagenet_v1",
    "placement": "classifier_feature_residual_v1", "output_init": "zero",
    "start_phase": "finetune",
}


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def tensor_digest(tensors):
    digest = hashlib.sha256()
    for name in sorted(tensors):
        value = tensors[name].detach().cpu().contiguous()
        digest.update(json.dumps([name, list(value.shape), str(value.dtype)]).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def preserve_rng():
    """Preparation must not change initialization, augmentation or loader RNG."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    with torch.random.fork_rng():
        try:
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def validate_dictionary(prototypes, priors, counts, config, feature_dim=None):
    if prototypes.ndim != 2 or min(prototypes.shape) < 1:
        raise ValueError("DPBA prototypes must be nonempty [K,D]")
    k, dim = prototypes.shape
    if feature_dim is not None and dim != feature_dim:
        raise ValueError("DPBA dictionary feature dimension mismatch")
    if prototypes.dtype != torch.float32 or priors.dtype != torch.float32 or counts.dtype != torch.int64:
        raise ValueError("DPBA dictionary requires FP32 prototypes/priors and int64 counts")
    if priors.shape != (k,) or counts.shape != (k,):
        raise ValueError("DPBA dictionary counts/prior shape mismatch")
    if not torch.isfinite(prototypes).all() or not torch.isfinite(priors).all() or (counts <= 0).any():
        raise ValueError("DPBA dictionary must be finite with positive counts")
    expected = counts.float() / counts.sum() if config.prior == "empirical" else torch.full_like(priors, 1 / k)
    if not torch.allclose(priors, expected, atol=1e-7, rtol=1e-6):
        raise ValueError("DPBA prior does not match declared counts/mode")


class DPBAHead(nn.Module):
    buffer_names = ("prototypes", "priors", "counts")

    def __init__(self, feature_dim, config, prototypes, priors, counts):
        super().__init__()
        if not config.enabled:
            raise ValueError("DPBAHead requires enabled config")
        validate_dictionary(prototypes, priors, counts, config, feature_dim)
        self.config = config
        self.feature_dim = feature_dim
        for name, value in zip(self.buffer_names, (prototypes, priors, counts)):
            self.register_buffer(name, value.detach().clone())
        self.register_buffer("dpba_active", torch.tensor(False))
        d = config.hidden_dim
        self.input_projection = nn.Sequential(nn.Linear(feature_dim, d), nn.LayerNorm(d, eps=config.norm_eps))
        self.input_linear = nn.Linear(d, d)
        self.condition_linear = None
        self.dictionary_projection = None
        self.free_condition = None
        if config.control in ("domain", "random_partition"):
            self.dictionary_projection = nn.Sequential(nn.Linear(feature_dim, d), nn.LayerNorm(d, eps=config.norm_eps))
        if config.control != "adapter_only":
            self.condition_linear = nn.Linear(d, d)
        if config.control == "free_condition":
            self.free_condition = nn.Parameter(torch.zeros(d))
        self.output_norm = nn.LayerNorm(d, eps=config.norm_eps)
        self.output_projection = nn.Linear(d, feature_dim)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def condition(self):
        if self.dictionary_projection is not None:
            return (self.dictionary_projection(self.prototypes) * self.priors[:, None]).sum(0)
        return self.free_condition

    def forward(self, features):
        if features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise ValueError("DPBA expects classifier features [B,D]")
        if not bool(self.dpba_active) or self.config.strength == 0:
            return features
        hidden = self.input_linear(self.input_projection(features))
        condition = self.condition()
        if condition is not None:
            hidden = hidden + self.condition_linear(condition)
        delta = self.output_projection(self.output_norm(hidden))
        return features + self.config.strength * delta

    def dictionary(self):
        return {name: getattr(self, name) for name in self.buffer_names}


def install_dpba(network, config, dictionary, metadata):
    if not config.enabled:
        return
    if getattr(network, "dpba_head", None) is not None:
        raise ValueError("DPBA already installed")
    with preserve_rng():
        head = DPBAHead(network.classifier.in_features, config, **dictionary)
    parameter = next(network.parameters())
    network.dpba_head = head.to(device=parameter.device)
    network.dpba_metadata = metadata


def set_dpba_phase(network, phase):
    if isinstance(network, nn.DataParallel):
        network = network.module
    head = getattr(network, "dpba_head", None)
    if head is not None:
        head.dpba_active.fill_(phase == "finetune")
