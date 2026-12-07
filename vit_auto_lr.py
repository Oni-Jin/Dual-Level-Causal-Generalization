import math

import torch
from training_report import EvaluationTotals


@torch.no_grad()
def source_validation_loss(loaders, network, criterion, device, return_metrics=False):
    """Preserve Auto-LR loss; optionally collect sample-level report metrics."""
    if not loaders:
        raise ValueError("Auto-LR needs at least one source validation domain")
    was_training = network.training
    network.eval()
    domain_losses = []
    domain_metrics = []
    all_samples = EvaluationTotals() if return_metrics else None
    try:
        for loader in loaders:
            total = 0.0
            batches = 0
            samples = EvaluationTotals() if return_metrics else None
            for images, target in loader:
                images = images.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                output = network(images)
                loss = float(criterion(output, target).item())
                if not math.isfinite(loss):
                    raise ValueError("Source validation loss must be finite")
                total += loss
                batches += 1
                if samples is not None:
                    samples.update(output, target, loss)
            if batches == 0:
                raise ValueError("Each source validation domain needs examples")
            domain_losses.append(total / batches)
            if samples is not None:
                all_samples.merge(samples)
                domain_metrics.append(samples.as_dict())
    finally:
        network.train(was_training)
    schedule_loss = sum(domain_losses) / len(domain_losses)
    if return_metrics:
        return schedule_loss, domain_losses, {
            "per_domain": domain_metrics,
            "overall": all_samples.as_dict(),
        }
    return schedule_loss, domain_losses


class ViTAutoLR:
    """Record the learning-rate events needed to replay stage one."""

    SCHEDULER_CONFIG = {
        "mode": "min",
        "factor": 0.1,
        "patience": 1,
        "threshold": 1e-4,
        "threshold_mode": "rel",
        "cooldown": 0,
        "min_lr": 0,
        "eps": 1e-8,
    }

    def __init__(self, config, max_updates, interval, monitor="loss"):
        if max_updates < 1 or interval < 1:
            raise ValueError("Auto-LR max_updates and interval must be positive")
        if monitor not in ("loss", "accuracy"):
            raise ValueError("Auto-LR monitor must be loss or accuracy")
        self.config = config
        self.max_updates = max_updates
        self.interval = interval
        self.monitor = monitor
        self.scheduler = None
        self.lr_events = [{
            "update": 1,
            "lr": config.warmup_lr if config.warmup else config.finetune_lr,
        }]
        self.validation_history = []
        self.lr_decays = 0
        self.stop_update = None
        self.stop_reason = None
        self.completed_updates = 0
        self.phase = "warmup" if config.warmup else "finetune"

    def finish_update(self, update, phase):
        if update != self.completed_updates + 1:
            raise ValueError("Auto-LR updates must be consecutive")
        self.completed_updates = update
        self.phase = phase

    def prepare_update(self, update, phases):
        if phases.phase != "finetune" or self.scheduler is not None:
            return
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            phases.optimizer,
            **{**self.SCHEDULER_CONFIG,
               "mode": "max" if self.monitor == "accuracy" else "min"},
        )
        if self.config.warmup:
            self.lr_events.append({
                "update": update,
                "lr": phases.optimizer.param_groups[0]["lr"],
            })

    def should_validate(self, update, phase):
        return update == self.max_updates or (
            phase == "finetune" and update % self.interval == 0
        )

    def observe(self, update, value, optimizer, domain_losses=None):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("Source validation metric must be finite")
        old_lr = float(optimizer.param_groups[0]["lr"])
        if self.scheduler is not None:
            self.scheduler.step(value)
        new_lr = float(optimizer.param_groups[0]["lr"])
        decayed = new_lr < old_lr
        if decayed:
            self.lr_decays += 1
            if self.lr_decays == 3:
                self.stop_update = update
                self.stop_reason = "third_decay"
            elif update < self.max_updates:
                self.lr_events.append({"update": update + 1, "lr": new_lr})
        self.validation_history.append({
            "update": update,
            "metric": value,
            "monitor": self.monitor,
            "loss": value if self.monitor == "loss" else None,
            "domain_losses": list(domain_losses) if domain_losses is not None else None,
            "lr_before": old_lr,
            "lr_after": new_lr,
            "decayed": decayed,
        })
        if update == self.max_updates and self.stop_reason is None:
            self.stop_update = update
            self.stop_reason = "max_updates"
        return decayed

    def metadata(self):
        return {
            "enabled": True,
            "max_updates": self.max_updates,
            "completed_updates": self.completed_updates,
            "phase": self.phase,
            "val_interval": self.interval,
            "monitor": self.monitor,
            "scheduler": {
                **self.SCHEDULER_CONFIG,
                "mode": "max" if self.monitor == "accuracy" else "min",
            },
            "best_loss": (
                float(self.scheduler.best)
                if self.monitor == "loss" and self.scheduler is not None
                and math.isfinite(float(self.scheduler.best)) else None
            ),
            "best_metric": (
                float(self.scheduler.best)
                if self.scheduler is not None
                and math.isfinite(float(self.scheduler.best)) else None
            ),
            "lr_decays": self.lr_decays,
            "stop_update": self.stop_update,
            "stop_reason": self.stop_reason,
            "lr_events": list(self.lr_events),
            "validation_history": list(self.validation_history),
        }
