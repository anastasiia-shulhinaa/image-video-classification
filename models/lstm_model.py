import torch
import torch.nn as nn
import torchvision.models as tvm


class LSTMClassifier(nn.Module):
    """
    Frame-level CNN feature extractor (ResNet50) + temporal LSTM classifier.

    Pipeline:
      1. Each frame is passed through ResNet50 (without the FC head) → 2048-dim vector.
      2. The sequence of frame vectors is fed to a bidirectional LSTM.
      3. The last hidden state is classified as real or fake.

    Input : (B, T, 3, H, W) — B videos, T frames each
    Output: (B, 2)           — logits for [real, fake]
    """

    def __init__(
        self,
        feature_dim: int = 2048,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        num_classes: int = 2,
        freeze_cnn: bool = True,
    ):
        super().__init__()

        resnet = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V1)
        # Remove the final fully-connected layer; output: (B*T, 2048, 1, 1)
        self.cnn = nn.Sequential(*list(resnet.children())[:-1])

        if freeze_cnn:
            for p in self.cnn.parameters():
                p.requires_grad = False

        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=False,
        )

        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = x.shape

        # Extract per-frame features
        frames = x.view(B * T, C, H, W)
        features = self.cnn(frames)           # (B*T, 2048, 1, 1)
        features = features.view(B, T, -1)    # (B, T, 2048)

        # Temporal modeling — use the last layer's hidden state
        _, (h_n, _) = self.lstm(features)     # h_n: (num_layers, B, hidden)
        last_hidden = h_n[-1]                 # (B, hidden)

        return self.classifier(last_hidden)
