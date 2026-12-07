import hashlib
from pathlib import Path

import torch
from torch import nn
from models.dvca import DVCAConfig, DVCAHead
from privacy import public_path


DINO_REPO = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"
DINO_ENTRYPOINT = "dinov2_vitb14"
DINO_WEIGHTS_URL = (
    "https://dl.fbaipublicfiles.com/dinov2/"
    "dinov2_vitb14/dinov2_vitb14_pretrain.pth"
)
DEFAULT_WEIGHTS = (
    Path(__file__).resolve().parents[1]
    / "model_checkpoints2/dinov2_vitb14_pretrain.pth"
)


class DinoV2Classifier(nn.Module):
    """Concatenate four normalized CLS tokens and the last patch-token mean."""

    def __init__(self, backbone, num_classes, dvca_config=None,
                 feature_mode="concat"):
        super().__init__()
        if num_classes <= 0:
            raise ValueError("num_classes must be positive")
        if getattr(backbone, "embed_dim", None) != 768:
            raise ValueError("DINOv2 ViT-B/14 must have embed_dim=768")
        if getattr(backbone, "num_register_tokens", 0) != 0:
            raise ValueError("The ERM++ feature definition requires no register tokens")
        self.backbone = backbone
        if feature_mode not in ("concat", "cls"):
            raise ValueError("feature_mode must be concat or cls")
        self.feature_mode = feature_mode
        self.classifier = nn.Linear(5 * 768 if feature_mode == "concat" else 768,
                                    num_classes)
        self.dpba_head = None
        self.cifa_head = None
        self.dvca_config = dvca_config or DVCAConfig()
        self.dvca_head = (
            DVCAHead(
                in_dim=768,
                hidden_dim=self.dvca_config.hidden_dim,
                projection_dim=self.dvca_config.projection_dim,
                pooling=self.dvca_config.pooling,
                encoder_layers=self.dvca_config.encoder_layers,
            ) if self.dvca_config.enabled else None
        )

    def _features_and_tokens(self, images):
        layers = self.backbone.get_intermediate_layers(
            images, n=4, return_class_token=True
        )
        if len(layers) != 4:
            raise RuntimeError("DINOv2 must return four intermediate layers")
        cls_features = [cls for _, cls in layers]
        patch_mean = layers[-1][0].mean(dim=1)
        features = (torch.cat(cls_features + [patch_mean], dim=1)
                    if self.feature_mode == "concat" else cls_features[-1])
        if features.shape[1] != self.classifier.in_features:
            raise RuntimeError(
                f"Expected {self.classifier.in_features} features, got {features.shape[1]}"
            )
        return features, layers[-1][0]

    def forward_features(self, images):
        return self._features_and_tokens(images)[0]

    def forward_features_and_tokens(self, images):
        return self._features_and_tokens(images)

    def classify_features(self, features, patch_tokens=None, return_cifa_diagnostics=False):
        diagnostics = {}
        if self.dpba_head is not None:
            features = self.dpba_head(features)
        if self.cifa_head is not None and self.cifa_head.effective:
            if patch_tokens is None:
                raise ValueError("Active CIFA requires patch tokens")
            if return_cifa_diagnostics:
                delta, diagnostics = self.cifa_head(patch_tokens, return_diagnostics=True)
                diagnostics['residual_ratio'] = (delta.detach().norm(dim=1) /
                                                  features.detach().norm(dim=1).clamp_min(1e-12))
            else:
                delta = self.cifa_head(patch_tokens)
            features = features + delta
        logits = self.classifier(features)
        return (logits, diagnostics) if return_cifa_diagnostics else logits

    def forward(self, images, return_aux=False, return_features=False, return_cifa_diagnostics=False):
        features, tokens = self._features_and_tokens(images)
        result = self.classify_features(features, tokens, return_cifa_diagnostics)
        logits, diagnostics = result if return_cifa_diagnostics else (result, {})
        if not return_aux and not return_features and not return_cifa_diagnostics:
            return logits
        result = {"logits": logits}
        if return_cifa_diagnostics:
            result['cifa_diagnostics'] = diagnostics
        if return_features:
            result["features"] = features
        if return_aux:
            if self.dvca_head is None:
                raise ValueError("DVCA auxiliary output requires an enabled DVCA head")
            result.update(self.dvca_head(tokens))
        return result


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_dinov2_classifier(num_classes, weights_path=None, force_hub=False,
                             dvca_config=None, feature_mode="concat"):
    """Load official pretrained weights, preferring a local checkpoint if present.

    An explicit weights_path must exist. Without one, the official Hub weights
    are downloaded if the repository's default checkpoint is unavailable.
    """
    if force_hub and weights_path:
        raise ValueError("force_hub cannot be combined with weights_path")
    path = Path(weights_path).expanduser() if weights_path else DEFAULT_WEIGHTS
    if weights_path and not path.is_file():
        raise FileNotFoundError(
            f"DINOv2 weights not found: {public_path(path)}. "
            "For external weights, pass their local location with --dinov2-weights."
        )

    use_local_weights = path.is_file() and not force_hub
    backbone = torch.hub.load(
        DINO_REPO,
        DINO_ENTRYPOINT,
        pretrained=not use_local_weights,
        skip_validation=True,
    )
    if use_local_weights:
        # Strict loading rejects a wrong or incomplete pretrained checkpoint.
        state_dict = torch.load(path, map_location="cpu")
        backbone.load_state_dict(state_dict, strict=True)
        # Preserve a usable relative reference inside this package; external
        # weights are identified by filename and SHA-256, not personal paths.
        weight_source = public_path(path.resolve(), Path(__file__).resolve().parents[1])
        weight_sha256 = _sha256(path)
    else:
        weight_source = DINO_WEIGHTS_URL
        weight_sha256 = None

    model = DinoV2Classifier(
        backbone, num_classes, dvca_config=dvca_config, feature_mode=feature_mode
    )
    provenance = {
        "hub_repo": DINO_REPO,
        "hub_entrypoint": DINO_ENTRYPOINT,
        "weights": weight_source,
        "weights_sha256": weight_sha256,
        "num_classes": num_classes,
        "feature_dim": model.classifier.in_features,
        "feature_mode": feature_mode,
    }
    return model, provenance
