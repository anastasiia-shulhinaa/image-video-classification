import torch
import torch.nn as nn
import torchvision.models as tvm

_BACKBONES = {
    "resnet18": {
        "factory": tvm.resnet18,
        "weights": tvm.ResNet18_Weights.IMAGENET1K_V1,
        "feature_dim": 512,
        # Children indices of the last trainable block (layer4)
        "last_block_attr": "layer4",
    },
    "efficientnet_b0": {
        "factory": tvm.efficientnet_b0,
        "weights": tvm.EfficientNet_B0_Weights.IMAGENET1K_V1,
        "feature_dim": 1280,
        # features[-1] is MBConv block 8 — the last convolutional stage
        "last_block_attr": None,   # handled separately (index-based)
    },
}


def _build_extractor(backbone: str):
    """
    Return (features_module, avgpool_module, feature_dim, last_block).

    All parameters are frozen except last_block, which is returned separately
    so the caller can decide whether to unfreeze it.
    """
    cfg = _BACKBONES[backbone]
    model = cfg["factory"](weights=cfg["weights"])

    if backbone == "resnet18":
        # avgpool is part of the Sequential, so keep it together
        extractor = nn.Sequential(*list(model.children())[:-1])
        # Freeze everything first
        for p in extractor.parameters():
            p.requires_grad = False
        # Last trainable block is layer4 (index 6 in children list)
        last_block = extractor[6]   # resnet18 children: conv1,bn1,relu,maxpool,layer1..4,avgpool

    else:  # efficientnet_b0
        extractor = nn.Sequential(model.features, model.avgpool)
        for p in extractor.parameters():
            p.requires_grad = False
        # model.features is a Sequential of 9 blocks (indices 0–8).
        # Block 8 is the last MBConv stage (1×1 conv + BN + SiLU before pooling).
        last_block = extractor[0][-1]   # extractor[0] = features, [-1] = block 8

    return extractor, cfg["feature_dim"], last_block


class CnnLstmClassifier(nn.Module):
    """
    Partially-frozen CNN (EfficientNet-B0 or ResNet18) + mean pooling classifier.

    Mean pooling over T frame features is simpler than LSTM and less prone to
    overfitting on small datasets. Each frame contributes equally to the decision.

    Architecture:
      1. T frames → frozen CNN trunk → last CNN block (trainable) → (B, T, D)
      2. Mean over T → (B, D)
      3. Dropout → Linear(D → 2)

    Input : (B, T, 3, H, W)
    Output: (B, 2)  — logits [REAL, FAKE]
    """

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        hidden_size: int = 128,   # kept for API compatibility, unused with mean pooling
        num_layers: int = 1,      # kept for API compatibility, unused with mean pooling
        dropout: float = 0.5,
        num_classes: int = 2,
    ):
        super().__init__()
        if backbone not in _BACKBONES:
            raise ValueError(f"backbone must be one of {list(_BACKBONES)}")

        self.extractor, feature_dim, last_block = _build_extractor(backbone)

        for p in last_block.parameters():
            p.requires_grad = True

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, num_classes),
        )

        frozen    = sum(p.numel() for p in self.extractor.parameters() if not p.requires_grad)
        tuned_cnn = sum(p.numel() for p in self.extractor.parameters() if p.requires_grad)
        head      = sum(p.numel() for p in self.classifier.parameters())
        print(f"[CnnMeanPool] backbone={backbone}  frozen={frozen/1e6:.2f}M"
              f"  tuned_cnn={tuned_cnn/1e6:.2f}M  head={head/1e6:.2f}M")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape

        feat = self.extractor(x.view(B * T, C, H, W))  # (B*T, D, 1, 1)
        feat = feat.flatten(1).view(B, T, -1)           # (B, T, D)
        feat = feat.mean(dim=1)                         # (B, D) — mean over frames

        return self.classifier(feat)
