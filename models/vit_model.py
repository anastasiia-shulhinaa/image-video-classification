import timm
import torch
import torch.nn as nn

_BACKBONES = {
    # name -> timm model id. ViT-S/16 (~21.7M params) is size-matched to
    # EfficientNetV2-S (~21.5M), enabling a fair CNN-vs-Transformer comparison.
    "vit_small_patch16_224": "vit_small_patch16_224",
    "vit_base_patch16_224":  "vit_base_patch16_224",
    "deit_small_patch16_224": "deit_small_patch16_224",
}


class ViTClassifier(nn.Module):
    """
    Vision Transformer fine-tuned for binary deepfake classification.

    Input : (B, 3, 224, 224) — normalized RGB image
    Output: (B, 2)            — logits for [real, fake]

    Default backbone is vit_small_patch16_224 (~21.7M params), chosen to match
    the CNNClassifier's EfficientNetV2-S (~21.5M) so the two architectures can be
    compared at equal capacity. Unlike a CNN, a ViT has no convolutional inductive
    bias — it learns spatial relationships purely through self-attention over
    16x16 image patches.
    """

    def __init__(
        self,
        num_classes: int = 2,
        backbone: str = "vit_small_patch16_224",
        dropout: float = 0.4,
        pretrained: bool = True,
    ):
        super().__init__()
        if backbone not in _BACKBONES:
            raise ValueError(f"backbone must be one of {list(_BACKBONES)}")

        # num_classes=0 strips timm's head, leaving a feature extractor that
        # outputs the pooled CLS embedding; we attach our own dropout + linear.
        self.backbone = timm.create_model(
            _BACKBONES[backbone], pretrained=pretrained, num_classes=0
        )
        in_features = self.backbone.num_features
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)
