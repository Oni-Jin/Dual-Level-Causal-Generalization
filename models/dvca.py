import math
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class DVCAConfig:
    enabled: bool = False
    hidden_dim: int = 256
    projection_dim: int = 128
    pooling: str = "attention"
    encoder_layers: int = 1
    temperature: float = 0.1
    weight: float = 0.1

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("DVCA enabled must be a boolean")
        for name in ("hidden_dim", "projection_dim"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"DVCA {name} must be a positive integer")
        if type(self.encoder_layers) is not int or self.encoder_layers not in (0, 1):
            raise ValueError("DVCA encoder_layers must be 0 or 1")
        if self.pooling not in ("attention", "avg"):
            raise ValueError("DVCA pooling must be attention or avg")
        if (type(self.temperature) not in (int, float)
                or not math.isfinite(self.temperature) or self.temperature <= 0):
            raise ValueError("DVCA temperature must be finite and positive")
        if (type(self.weight) not in (int, float)
                or not math.isfinite(self.weight) or self.weight < 0):
            raise ValueError("DVCA weight must be finite and nonnegative")

    def as_dict(self):
        return asdict(self)


class DVCAHead(nn.Module):
    """Pool spatial image tokens without replacing the ERM++ classifier.

    ``pooled`` is the representation intended for future dictionary export;
    ``embedding`` is a separate, normalized training-only contrastive output.
    The average-pooling control keeps exactly the same projection and encoder.
    """

    def __init__(
        self,
        in_dim=2048,
        hidden_dim=256,
        projection_dim=128,
        pooling="attention",
        encoder_layers=1,
    ):
        super().__init__()
        if min(in_dim, hidden_dim, projection_dim) <= 0:
            raise ValueError("DVCA feature dimensions must be positive.")
        if pooling not in ("attention", "avg"):
            raise ValueError("DVCA pooling must be 'attention' or 'avg'.")
        if encoder_layers not in (0, 1):
            raise ValueError("Stage-one DVCA supports zero or one encoder layer.")
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.projection_dim = projection_dim
        self.pooling = pooling
        self.encoder_layers = encoder_layers

        self.input_projection = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim)
        )
        if encoder_layers:
            # The default d=256 uses eight heads. Smaller test/ablation widths
            # select the largest divisor up to eight. batch_first is available
            # in the project's PyTorch 1.12 environment; no newer API is used.
            num_heads = next(
                n for n in range(min(8, hidden_dim), 0, -1) if hidden_dim % n == 0
            )
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=4 * hidden_dim,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        else:
            self.encoder = nn.Identity()

        # A bias common to every token would cancel inside softmax.
        self.attention_score = (
            nn.Linear(hidden_dim, 1, bias=False)
            if pooling == "attention"
            else None
        )
        self.projector = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, projection_dim),
        )

    def forward(self, tokens):
        """Return pooled features, unit embeddings and token probabilities."""
        if tokens.ndim != 3 or tokens.shape[-1] != self.in_dim:
            raise ValueError(
                "DVCA expects tokens [batch, tokens, {}], got {}.".format(
                    self.in_dim, tuple(tokens.shape)
                )
            )
        if tokens.shape[0] == 0 or tokens.shape[1] == 0:
            raise ValueError("DVCA requires a nonempty batch and token sequence.")
        hidden = self.encoder(self.input_projection(tokens))
        if self.pooling == "attention":
            # GOAT Eq. (23): alpha=softmax(tanh(H) Wa), pool=tanh(alpha^T H).
            attention = self.attention_score(torch.tanh(hidden)).squeeze(-1)
            attention = torch.softmax(attention, dim=1)
        else:
            attention = hidden.new_full(
                hidden.shape[:2], 1.0 / hidden.shape[1]
            )
        # Keep the outer tanh in the avg control to isolate the pooling rule.
        pooled = torch.tanh(torch.sum(attention.unsqueeze(-1) * hidden, dim=1))
        embedding = F.normalize(self.projector(pooled), p=2, dim=-1)
        return {"pooled": pooled, "embedding": embedding, "attention": attention}


def supervised_contrastive_loss(features, labels, temperature=0.1):
    """All-anchor supervised contrastive loss for ``[B, 2, D]`` features.

    Both views of each image are anchors. Its other view and every view of
    same-class images are positives; the anchor itself is excluded from both
    positives and the denominator. Each anchor averages its positive log
    probabilities, so classes with more positives do not get larger weights.

    We normalize here as well as in DVCAHead so a caller cannot accidentally
    change the effective temperature by scaling embeddings. Float16/bfloat16
    logits are promoted to float32; logsumexp avoids exponential overflow.
    With B=1 there is one positive and no negative: the valid loss is zero.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Contrastive temperature must be finite and positive.")
    if features.ndim != 3 or features.shape[1] != 2:
        raise ValueError("Contrastive features must have shape [batch, 2, dim].")
    if features.shape[0] == 0 or features.shape[2] == 0:
        raise ValueError("Contrastive loss requires nonempty features.")
    if labels.ndim != 1 or labels.shape[0] != features.shape[0]:
        raise ValueError("Contrastive labels must have shape [batch].")
    if not features.is_floating_point():
        raise ValueError("Contrastive features must be floating point.")

    if features.dtype in (torch.float16, torch.bfloat16):
        features = features.float()
    flattened = F.normalize(features.reshape(-1, features.shape[-1]), dim=-1)
    labels = labels.to(device=features.device).repeat_interleave(2)
    self_mask = torch.eye(flattened.shape[0], dtype=torch.bool, device=features.device)
    positives = labels[:, None].eq(labels[None, :]) & ~self_mask
    logits = torch.matmul(flattened, flattened.T) / temperature
    # Subtracting a detached maximum is invariant under log-softmax. The self
    # score is finite here; masking only the denominator avoids 0 * -inf NaNs.
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    denominator = torch.logsumexp(logits.masked_fill(self_mask, -torch.inf), dim=1)
    log_probabilities = logits - denominator.unsqueeze(1)
    positive_log_probs = torch.where(
        positives, log_probabilities, torch.zeros_like(log_probabilities)
    )
    return -(positive_log_probs.sum(dim=1) / positives.sum(dim=1)).mean()
