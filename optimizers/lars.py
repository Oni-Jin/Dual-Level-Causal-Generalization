import torch


class LARS(torch.optim.Optimizer):
    """Apply layer-wise rate scaling to parameters with more than one dimension."""

    def __init__(
        self, params, lr=0.0, weight_decay=0.0, momentum=0.9,
        trust_coefficient=0.001,
    ):
        if lr < 0 or weight_decay < 0 or momentum < 0 or trust_coefficient < 0:
            raise ValueError("LARS hyperparameters must be nonnegative")
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            trust_coefficient=trust_coefficient,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for param in group["params"]:
                update = param.grad
                if update is None:
                    continue
                if param.ndim > 1:
                    update = update.add(param, alpha=group["weight_decay"])
                    param_norm = torch.norm(param)
                    update_norm = torch.norm(update)
                    one = torch.ones_like(param_norm)
                    scale = torch.where(
                        param_norm > 0,
                        torch.where(
                            update_norm > 0,
                            group["trust_coefficient"] * param_norm / update_norm,
                            one,
                        ),
                        one,
                    )
                    update = update.mul(scale)
                state = self.state[param]
                if "mu" not in state:
                    state["mu"] = torch.zeros_like(param)
                momentum_buffer = state["mu"]
                momentum_buffer.mul_(group["momentum"]).add_(update)
                param.add_(momentum_buffer, alpha=-group["lr"])
        return loss
