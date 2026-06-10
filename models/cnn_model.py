import torch
import torch.nn as nn
import torchvision.models as tvm

_BACKBONES = {
    "efficientnet_b0":   (tvm.efficientnet_b0,   tvm.EfficientNet_B0_Weights.IMAGENET1K_V1),
    "efficientnet_b3":   (tvm.efficientnet_b3,   tvm.EfficientNet_B3_Weights.IMAGENET1K_V1),
    "efficientnet_v2_s": (tvm.efficientnet_v2_s, tvm.EfficientNet_V2_S_Weights.IMAGENET1K_V1),
    "efficientnet_v2_m": (tvm.efficientnet_v2_m, tvm.EfficientNet_V2_M_Weights.IMAGENET1K_V1),
}


class CNNClassifier(nn.Module):
    """
    EfficientNet fine-tuned for binary deepfake classification.

    Input : (B, 3, 224, 224) — normalized RGB image
    Output: (B, 2)            — logits for [real, fake]

    Default backbone is efficientnet_v2_s (21M params, significantly better
    generalization than b0 on downstream tasks).
    """

    def __init__(
        self,
        num_classes: int = 2,
        backbone: str = "efficientnet_v2_s",
        dropout: float = 0.4,
    ):
        super().__init__()
        if backbone not in _BACKBONES:
            raise ValueError(f"backbone must be one of {list(_BACKBONES)}")

        factory, weights = _BACKBONES[backbone]
        self.backbone = factory(weights=weights)

        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier[1] = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
