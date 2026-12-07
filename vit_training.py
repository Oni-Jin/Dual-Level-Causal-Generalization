from dataclasses import asdict, dataclass
from typing import Optional

import torch

from optimizers.lars import LARS
from models.dpba import set_dpba_phase
from models.cifa import set_cifa_phase


@dataclass(frozen=True)
class ViTTrainingConfig:
    warmup: bool = True
    lars: bool = True
    attention_tuning: bool = True
    warmup_steps: int = 2500
    warmup_lr: float = 0.1
    finetune_lr: float = 5e-5
    weight_decay: float = 0.0
    momentum: float = 0.9
    trust_coefficient: float = 0.001
    optimizer: Optional[str] = None

    def __post_init__(self):
        if self.warmup_steps < 0:
            raise ValueError("ViT warmup_steps must be nonnegative")
        if self.warmup and self.warmup_steps <= 0:
            raise ValueError("ViT warmup_steps must be positive when warmup is enabled")
        if self.warmup_lr < 0 or self.finetune_lr < 0 or self.weight_decay < 0:
            raise ValueError("ViT learning rates and weight_decay must be nonnegative")
        if self.optimizer not in (None, "lars", "sgd", "adam"):
            raise ValueError("ViT optimizer must be lars, sgd, or adam")

    def as_dict(self):
        return asdict(self)


class ViTOptimizerPhases:
    """Own the trainable set and optimizer for each ViT update phase."""

    def __init__(self, model, config):
        self.model = model
        self.network = (
            model.module if isinstance(model, torch.nn.DataParallel) else model
        )
        self.config = config
        self.completed_updates = 0
        self.phase = None
        self.optimizer = None
        if config.warmup:
            self._start_warmup()
        else:
            self._start_finetune()

    def _make_optimizer(self, params, lr):
        name = self.config.optimizer or ("lars" if self.config.lars else "sgd")
        if name == "lars":
            return LARS(
                params,
                lr=lr,
                weight_decay=self.config.weight_decay,
                momentum=self.config.momentum,
                trust_coefficient=self.config.trust_coefficient,
            )
        if name == "adam":
            return torch.optim.Adam(
                params, lr=lr, weight_decay=self.config.weight_decay
            )
        return torch.optim.SGD(
            params, lr=lr, weight_decay=self.config.weight_decay,
            momentum=self.config.momentum,
        )

    def _assert_trainable(self, expected):
        actual = {id(p) for p in self.model.parameters() if p.requires_grad}
        expected_ids = {id(p) for p in expected}
        if actual != expected_ids:
            raise RuntimeError("ViT trainable parameter set does not match the phase")

    def _start_warmup(self):
        self.model.zero_grad(set_to_none=True)
        self.network.backbone.requires_grad_(False)
        self.network.classifier.requires_grad_(True)
        dvca_head = getattr(self.network, "dvca_head", None)
        if dvca_head is not None:
            dvca_head.requires_grad_(False)
        dpba_head = getattr(self.network, "dpba_head", None)
        if dpba_head is not None:
            dpba_head.requires_grad_(False)
            set_dpba_phase(self.network, "warmup")
        cifa_head = getattr(self.network, "cifa_head", None)
        if cifa_head is not None:
            cifa_head.requires_grad_(False)
            set_cifa_phase(self.network, "warmup")
        params = list(self.network.classifier.parameters())
        self._assert_trainable(params)
        self.optimizer = self._make_optimizer(params, self.config.warmup_lr)
        self.phase = "warmup"

    def _start_finetune(self):
        self.model.zero_grad(set_to_none=True)
        for name, param in self.network.backbone.named_parameters():
            param.requires_grad_(
                not self.config.attention_tuning or ".attn." in f".{name}"
            )
        self.network.classifier.requires_grad_(True)
        dvca_head = getattr(self.network, "dvca_head", None)
        if dvca_head is not None:
            dvca_head.requires_grad_(True)
        head_params = list(self.network.classifier.parameters())
        dvca_params = list(dvca_head.parameters()) if dvca_head is not None else []
        backbone_params = [
            param for param in self.network.backbone.parameters()
            if param.requires_grad
        ]
        if self.config.attention_tuning and not backbone_params:
            raise RuntimeError("No attention parameters found in the DINOv2 backbone")
        dpba_head = getattr(self.network, "dpba_head", None)
        dpba_params = []
        if dpba_head is not None:
            dpba_head.requires_grad_(dpba_head.config.strength > 0)
            set_dpba_phase(self.network, "finetune")
            dpba_params = [p for p in dpba_head.parameters() if p.requires_grad]
        cifa_head = getattr(self.network, "cifa_head", None)
        cifa_params = []
        if cifa_head is not None:
            cifa_head.requires_grad_(cifa_head.config.strength > 0)
            set_cifa_phase(self.network, "finetune")
            cifa_params = [p for p in cifa_head.parameters() if p.requires_grad]
        expected = head_params + backbone_params + dvca_params + dpba_params + cifa_params
        self._assert_trainable(expected)
        params = [p for p in self.model.parameters() if p.requires_grad]
        auxiliary = dvca_params + dpba_params + cifa_params
        if auxiliary:
            auxiliary_ids = {id(p) for p in auxiliary}
            params = [{"params": [p for p in params if id(p) not in auxiliary_ids]}]
            for group in (dvca_params, dpba_params, cifa_params):
                if group:
                    params.append({"params": group})
        self.optimizer = self._make_optimizer(params, self.config.finetune_lr)
        self.phase = "finetune"

    def prepare_update(self, update):
        if update != self.completed_updates + 1:
            raise ValueError("ViT updates must be consecutive and one-based")
        if self.phase == "warmup" and update == self.config.warmup_steps + 1:
            self._start_finetune()
        return self.optimizer

    def finish_update(self, update):
        if update != self.completed_updates + 1:
            raise ValueError("ViT updates must be consecutive and one-based")
        self.completed_updates = update

    def checkpoint_metadata(self):
        return {
            "config": self.config.as_dict(),
            "phase": self.phase,
            "completed_updates": self.completed_updates,
            "optimizer": type(self.optimizer).__name__,
            "learning_rate": self.optimizer.param_groups[0]["lr"],
        }
