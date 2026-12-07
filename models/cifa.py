from dataclasses import asdict, dataclass
import math
import torch
from torch import nn
from models.dpba import preserve_rng


@dataclass(frozen=True)
class CIFAConfig:
    enabled: bool = False
    dictionary_mode: str = 'kmeans_sample'
    num_clusters: int = 24
    hidden_dim: int = 256
    num_heads: int = 8
    strength: float = 1.0
    seed: int = 0
    control: str = 'full'
    dictionary_encoder: str = 'frozen_pretrained_dinov2'
    dictionary_representation: str = 'last_normalized_patch_mean_v1'
    dictionary_transform: str = 'rgb_resize224_imagenet_v1'
    dictionary_update: str = 'none'
    normalization_before_clustering: str = 'none'
    attention_prior: str = 'none'
    classification_composition: str = 'dpba_plus_patch_cifa_residual_v1'
    local_token_source: str = 'raw_last_normalized_patch_tokens'
    start_phase: str = 'finetune'
    dropout: float = 0.0
    norm_eps: float = 1e-6
    gate_init: str = 'zero_logits'
    output_init: str = 'zero'

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError('CIFA enabled must be boolean')
        for name, minimum in [('num_clusters', 2), ('hidden_dim', 1), ('num_heads', 1)]:
            if type(getattr(self, name)) is not int or getattr(self, name) < minimum:
                raise ValueError('Invalid CIFA ' + name)
        if self.hidden_dim % self.num_heads:
            raise ValueError('CIFA hidden_dim must be divisible by num_heads')
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError('CIFA seed must be uint32')
        if type(self.strength) not in (float, int) or not math.isfinite(self.strength) or self.strength < 0:
            raise ValueError('CIFA strength must be finite and nonnegative')
        if self.dictionary_mode not in ('kmeans_sample', 'kmeans_mean', 'random_sample'):
            raise ValueError('Unsupported CIFA dictionary mode')
        if self.control not in ('full', 'local_only', 'learned_bank'):
            raise ValueError('Unsupported CIFA control')
        if self.dictionary_mode == 'random_sample' and self.control != 'full':
            raise ValueError('CIFA random_sample requires full control')
        for name, value in getattr(self, "fixed_fields", CIFA_FIXED_FIELDS).items():
            if getattr(self, name) != value:
                raise ValueError('Unsupported CIFA ' + name)

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) != set(cls.__dataclass_fields__):
            raise ValueError('CIFA requires complete config metadata')
        return cls(**value)


CIFA_FIXED_FIELDS = {
    name: field.default for name, field in CIFAConfig.__dataclass_fields__.items()
    if name not in ('enabled', 'dictionary_mode', 'num_clusters', 'hidden_dim',
                    'num_heads', 'strength', 'seed', 'control')
}


def validate_dictionary(representatives, cluster_counts, representative_indices,
                        config, sample_count=None):
    k = config.num_clusters
    if representatives.shape != (k, getattr(config, "token_dim", 768)) or representatives.dtype != torch.float32:
        raise ValueError('CIFA representatives must be float32 [K,token_dim]')
    if not torch.isfinite(representatives).all():
        raise ValueError('CIFA representatives must be finite')
    index_count = 0 if config.dictionary_mode == 'kmeans_mean' else k
    if representative_indices.dtype != torch.int64 or representative_indices.shape != (index_count,):
        raise ValueError('CIFA representative indices must be empty for means, otherwise int64 [K]')
    if (representative_indices < 0).any() or representative_indices.unique().numel() != index_count:
        raise ValueError('CIFA representative indices must be unique and nonnegative')
    if cluster_counts.dtype != torch.int64:
        raise ValueError('CIFA counts must be int64')
    if config.dictionary_mode in ('kmeans_sample', 'kmeans_mean'):
        if cluster_counts.shape != (k,) or (cluster_counts <= 0).any():
            raise ValueError('CIFA requires K nonempty clusters')
        n = int(cluster_counts.sum())
        if sample_count is not None and n != sample_count:
            raise ValueError('CIFA cluster counts differ from source count')
    else:
        if cluster_counts.shape != (0,):
            raise ValueError('CIFA random_sample has no cluster counts')
        n = sample_count
    if n is not None and (n < k or (representative_indices >= n).any()):
        raise ValueError('CIFA representative index outside source manifest')


class CIFAHead(nn.Module):
    buffer_names = ('representatives', 'cluster_counts', 'representative_indices')

    def __init__(self, feature_dim, config, representatives, cluster_counts,
                 representative_indices):
        super().__init__()
        if not config.enabled or feature_dim not in ((2048,) if getattr(config, 'token_dim', 768) == 2048 else (768, 3840)):
            raise ValueError('CIFA requires enabled config and architecture-matching feature dimension')
        validate_dictionary(representatives, cluster_counts, representative_indices, config)
        self.config, self.feature_dim = config, feature_dim
        self.token_dim = getattr(config, "token_dim", 768)
        for name, value in zip(self.buffer_names, (representatives, cluster_counts, representative_indices)):
            self.register_buffer(name, value.detach().clone())
        self.register_buffer('cifa_active', torch.tensor(False))
        d, eps = config.hidden_dim, config.norm_eps
        self.input_projection = nn.Sequential(nn.Linear(self.token_dim, d), nn.LayerNorm(d, eps=eps))
        self.self_attention = nn.MultiheadAttention(d, config.num_heads, dropout=0., batch_first=True)
        self.self_norm = nn.LayerNorm(d, eps=eps)
        self.dictionary_projection = self.cross_attention = self.cross_norm = None
        self.learned_bank = None
        if config.control != 'local_only':
            self.dictionary_projection = nn.Sequential(nn.Linear(self.token_dim, d), nn.LayerNorm(d, eps=eps))
            self.cross_attention = nn.MultiheadAttention(d, config.num_heads, dropout=0., batch_first=True)
            self.cross_norm = nn.LayerNorm(d, eps=eps)
        if config.control == 'learned_bank':
            self.learned_bank = nn.Parameter(torch.empty(config.num_clusters, self.token_dim))
            nn.init.normal_(self.learned_bank, std=.02)
        self.sum_norm = nn.LayerNorm(d, eps=eps)
        self.aug_gate, self.ori_gate = nn.Linear(d, 1), nn.Linear(d, 1)
        self.output_projection = nn.Linear(d, feature_dim)
        for linear in (self.aug_gate, self.ori_gate, self.output_projection):
            nn.init.zeros_(linear.weight)
            nn.init.zeros_(linear.bias)

    @property
    def effective(self):
        return bool(self.cifa_active) and self.config.strength > 0

    def dictionary(self):
        return {name: getattr(self, name) for name in self.buffer_names}

    def forward(self, tokens, return_diagnostics=False):
        if tokens.ndim != 3 or tokens.shape[-1] != self.token_dim or min(tokens.shape[:2]) < 1:
            raise ValueError('CIFA expects nonempty spatial tokens [B,L,token_dim]')
        if not self.effective:
            delta = tokens.new_zeros((tokens.shape[0], self.feature_dim))
            return (delta, {}) if return_diagnostics else delta
        x = self.input_projection(tokens)
        s = self.self_norm(x + self.self_attention(x, x, x, need_weights=False)[0])
        cross_weights = None
        if self.cross_attention is not None:
            bank = self.representatives if self.learned_bank is None else self.learned_bank
            z = self.dictionary_projection(bank).unsqueeze(0).expand(x.shape[0], -1, -1)
            c, cross_weights = self.cross_attention(x, z, z, need_weights=return_diagnostics,
                                                   average_attn_weights=False)
            s = s + self.cross_norm(x + c)
        r = self.sum_norm(s)
        gate = torch.sigmoid(self.aug_gate(r) + self.ori_gate(x))
        change = gate * (r - x)  # U-X, algebraically without another full token tensor.
        delta = self.config.strength * self.output_projection(change.mean(1))
        if not return_diagnostics:
            return delta
        with torch.no_grad():
            g = gate.detach().flatten(1)
            stats = {'gate_mean': g.mean(1), 'gate_std': g.std(1, unbiased=False),
                     'gate_saturated': ((g < .01) | (g > .99)).float().mean(1),
                     'residual_rms': delta.detach().square().mean(1).sqrt()}
            if cross_weights is not None:
                w = cross_weights.detach()
                stats['cross_entropy'] = -(w * w.clamp_min(1e-12).log()).sum(-1).mean((1, 2))
                stats['cross_max'] = w.max(-1).values.mean((1, 2))
                stats['bank_usage'] = w.mean((1, 2))
        return delta, stats


def install_cifa(network, config, dictionary, metadata):
    if not config.enabled:
        return
    if getattr(network, 'cifa_head', None) is not None:
        raise ValueError('CIFA already installed')
    with preserve_rng():
        torch.manual_seed(config.seed)
        head = CIFAHead(network.classifier.in_features, config, **dictionary)
    network.cifa_head = head.to(device=next(network.parameters()).device)
    network.cifa_metadata = metadata


def set_cifa_phase(network, phase):
    if isinstance(network, nn.DataParallel):
        network = network.module
    head = getattr(network, 'cifa_head', None)
    if head is not None:
        head.cifa_active.fill_(phase == 'finetune')
