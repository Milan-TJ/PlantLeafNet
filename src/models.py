"""
PlantLeafNet - Section 2: Model Definitions
EfficientNetB0 vs MobileNetV2 with custom classification heads.

Both models follow the same staged fine-tuning contract:
  Stage 1 — backbone frozen, only head trains
  Stage 2 — top N backbone layers unfrozen, differential learning rates

Usage:
    from models import build_model, get_param_groups
    model = build_model("efficientnet_b0", num_classes=38, dropout=0.4)
    param_groups = get_param_groups(model, backbone_lr=1e-4, head_lr=1e-3)
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import (
    EfficientNet_B0_Weights,
    MobileNet_V2_Weights,
)
from torchinfo import summary


# ---------------------------------------------------------------------------
# Custom Classification Head
# ---------------------------------------------------------------------------
class PlantDiseaseHead(nn.Module):
    """
    Replaces the pretrained classifier head with one suited for 38-class
    plant disease classification.

    Architecture:
        AdaptiveAvgPool  →  already done by backbone (outputs [B, features, 1, 1])
        Flatten          →  [B, features]
        BatchNorm1d      →  stabilizes activations coming from the backbone
        Dropout(p)       →  primary regularization against overfitting
        Linear(features → 512)
        SiLU activation  →  smooth, non-zero gradient everywhere (better than ReLU)
        BatchNorm1d      →  stabilizes before final projection
        Dropout(p * 0.5) →  lighter dropout before final layer
        Linear(512 → num_classes)

    WHY BatchNorm before Dropout (not after)?
        BatchNorm normalizes the distribution of activations. Applying it
        before Dropout means we normalize before randomly zeroing neurons,
        which gives BatchNorm stable statistics to work with.

    WHY SiLU (Swish) over ReLU?
        SiLU(x) = x * sigmoid(x). Unlike ReLU which hard-zeros negatives,
        SiLU allows small negative values to pass through smoothly.
        EfficientNet itself uses SiLU internally, so using it in the head
        keeps the activation function consistent across the model.
    """

    def __init__(self, in_features: int, num_classes: int, dropout: float = 0.4):
        super().__init__()
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.BatchNorm1d(in_features),
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 512),
            nn.SiLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


# ---------------------------------------------------------------------------
# Model Factory
# ---------------------------------------------------------------------------
def build_model(
    backbone_name: str,
    num_classes: int = 38,
    dropout: float = 0.4,
    pretrained: bool = True,
) -> nn.Module:
    """
    Builds a model with a pretrained backbone + custom head.
    The backbone is fully frozen after construction (Stage 1 ready).

    Args:
        backbone_name : "efficientnet_b0" or "mobilenet_v2"
        num_classes   : number of output classes (38 for full PlantVillage)
        dropout       : dropout probability in the custom head
        pretrained    : whether to load ImageNet weights

    Returns:
        nn.Module with .backbone and .classifier attributes
    """
    backbone_name = backbone_name.lower()

    if backbone_name == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        base = models.efficientnet_b0(weights=weights)
        # EfficientNetB0 final feature size: 1280
        in_features = base.classifier[1].in_features
        # Remove the original classifier
        base.classifier = nn.Identity()

    elif backbone_name == "mobilenet_v2":
        weights = MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        base = models.mobilenet_v2(weights=weights)
        # MobileNetV2 final feature size: 1280
        in_features = base.classifier[1].in_features
        # Remove the original classifier
        base.classifier = nn.Identity()

    else:
        raise ValueError(
            f"Unknown backbone '{backbone_name}'. "
            "Choose 'efficientnet_b0' or 'mobilenet_v2'."
        )

    # Wrap into a named structure so we can target layers by name
    model = _PlantLeafNet(
        backbone=base,
        head=PlantDiseaseHead(in_features, num_classes, dropout),
        backbone_name=backbone_name,
    )

    # Stage 1: freeze entire backbone
    freeze_backbone(model)

    return model


class _PlantLeafNet(nn.Module):
    """Internal wrapper that names backbone and classifier for easy access."""

    def __init__(self, backbone: nn.Module, head: nn.Module, backbone_name: str):
        super().__init__()
        self.backbone_name = backbone_name
        self.backbone = backbone
        self.classifier = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)  # [B, in_features] after Identity replaces head
        return self.classifier(features)


# ---------------------------------------------------------------------------
# Staged Fine-Tuning Helpers
# ---------------------------------------------------------------------------
def freeze_backbone(model: nn.Module) -> None:
    """
    Freeze all backbone parameters.
    Used at the start of Stage 1: only the custom head will train.

    WHY freeze first?
        The pretrained backbone's weights are carefully tuned for ImageNet.
        If we immediately allow the backbone to update with a randomly
        initialized head producing large, noisy gradients, we destroy the
        pretrained features ('catastrophic forgetting').

        By freezing the backbone and training only the head first, the head
        learns to 'read' the existing backbone features. Only then do we
        unfreeze the backbone for fine-tuning with a small learning rate.
    """
    for param in model.backbone.parameters():
        param.requires_grad = False
    print(f"Backbone frozen. Trainable params: {count_trainable(model):,}")


def unfreeze_top_layers(model: nn.Module, n_blocks: int = 3) -> None:
    """
    Unfreeze the last n_blocks of the backbone for Stage 2 fine-tuning.

    WHY only the last N blocks?
        Early backbone layers detect low-level features (edges, textures,
        colors) that are universal across all image domains. These transfer
        well from ImageNet and should stay frozen.

        Later layers detect high-level, domain-specific features (disease
        spots, leaf texture patterns). These benefit from fine-tuning on
        our specific dataset.

        Unfreezing everything risks overfitting and destroying general features.
        Unfreezing nothing leaves performance on the table.
        Unfreezing the last 3 blocks is the standard sweet spot.

    Block structure:
        EfficientNetB0 : features[0..8] → unfreeze features[5], [6], [7], [8]
        MobileNetV2    : features[0..18] → unfreeze features[15..18]
    """
    # First, make sure everything is still frozen
    for param in model.backbone.parameters():
        param.requires_grad = False

    # Get all child modules of the backbone's feature extractor
    if model.backbone_name == "efficientnet_b0":
        # EfficientNet backbone has model.backbone.features (a Sequential)
        feature_blocks = list(model.backbone.features.children())
    elif model.backbone_name == "mobilenet_v2":
        feature_blocks = list(model.backbone.features.children())
    else:
        raise ValueError(f"Unknown backbone: {model.backbone_name}")

    # Unfreeze last n_blocks
    for block in feature_blocks[-n_blocks:]:
        for param in block.parameters():
            param.requires_grad = True

    # Always unfreeze the head
    for param in model.classifier.parameters():
        param.requires_grad = True

    print(f"Unfroze last {n_blocks} backbone blocks.")
    print(f"Trainable params: {count_trainable(model):,}")


def get_param_groups(
    model: nn.Module,
    backbone_lr: float = 1e-4,
    head_lr: float = 1e-3,
) -> list:
    """
    Returns parameter groups with DIFFERENTIAL learning rates for Stage 2.

    WHY differential learning rates?
        The head is randomly initialized → needs a large LR to learn quickly.
        The backbone is pretrained → needs a tiny LR to fine-tune without
        destroying existing features.

        Using the same LR for both would either:
          - Too large: backbone features get destroyed
          - Too small: head learns too slowly

        Standard ratio is 10x: head_lr = 10 * backbone_lr.

    Usage with AdamW:
        param_groups = get_param_groups(model, backbone_lr=1e-4, head_lr=1e-3)
        optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    """
    backbone_params = [
        p for p in model.backbone.parameters() if p.requires_grad
    ]
    head_params = list(model.classifier.parameters())

    return [
        {"params": backbone_params, "lr": backbone_lr},
        {"params": head_params,     "lr": head_lr},
    ]


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def print_model_summary(model: nn.Module, input_size: tuple = (1, 3, 224, 224)):
    """Prints a Keras-style summary using torchinfo."""
    print(f"\n{'='*60}")
    print(f"  {model.backbone_name.upper()} + Custom Head")
    print(f"{'='*60}")
    summary(model, input_size=input_size, depth=3,
            col_names=["input_size", "output_size", "num_params", "trainable"])
    print(f"\nTotal params     : {count_total(model):,}")
    print(f"Trainable params : {count_trainable(model):,}")
    print(f"Frozen params    : {count_total(model) - count_trainable(model):,}\n")


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    for name in ["efficientnet_b0", "mobilenet_v2"]:
        print(f"\n{'─'*50}")
        print(f"Testing {name} ...")
        model = build_model(name, num_classes=38).to(device)

        # Stage 1 check: only head should be trainable
        print(f"[Stage 1] Trainable: {count_trainable(model):,} / {count_total(model):,}")
        assert count_trainable(model) == sum(
            p.numel() for p in model.classifier.parameters()
        ), "Stage 1 freeze failed!"

        # Forward pass
        dummy = torch.randn(2, 3, 224, 224).to(device)
        out = model(dummy)
        print(f"Output shape: {out.shape}")   # should be [2, 38]
        assert out.shape == (2, 38), f"Expected (2, 38), got {out.shape}"

        # Stage 2 check
        unfreeze_top_layers(model, n_blocks=3)
        print(f"[Stage 2] Trainable: {count_trainable(model):,} / {count_total(model):,}")

        print(f"{name} ✓")

    print("\nAll model tests passed ✓")
