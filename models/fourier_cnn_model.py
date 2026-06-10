import torch
import torch.nn as nn
import torchvision.models as tvm


def _make_efficientnet(backbone: str):
    """Return (features, avgpool, feature_dim) from an EfficientNet variant."""
    if backbone == "efficientnet_v2_s":
        m = tvm.efficientnet_v2_s(weights=tvm.EfficientNet_V2_S_Weights.IMAGENET1K_V1)
        dim = 1280
    elif backbone == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1)
        dim = 1280
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    return m.features, m.avgpool, dim


class FourierCNNClassifier(nn.Module):
    """
    Dual-branch deepfake classifier combining spatial and frequency domain features.

    CNN branch    : processes the original RGB image → spatial feature vector
    Fourier branch: converts RGB → log-FFT spectrum, processes with same backbone
                    architecture → frequency feature vector

    Both feature vectors are concatenated and passed to a shared classifier head.
    Independent pretrained weights for each branch allow each to specialize.

    Input : (B, 3, 224, 224) — ImageNet-normalized RGB image
    Output: (B, 2)            — logits [REAL, FAKE]
    """

    def __init__(
        self,
        backbone: str = "efficientnet_v2_s",
        dropout: float = 0.4,
        num_classes: int = 2,
    ):
        super().__init__()

        # --- CNN branch (spatial domain) ---
        cnn_feat, cnn_pool, feat_dim = _make_efficientnet(backbone)
        self.cnn_features = cnn_feat
        self.cnn_pool = cnn_pool

        # --- Fourier branch (frequency domain) ---
        fft_feat, fft_pool, _ = _make_efficientnet(backbone)
        self.fft_features = fft_feat
        self.fft_pool = fft_pool

        # --- Fusion classifier ---
        fused_dim = feat_dim * 2   # e.g. 1280 + 1280 = 2560
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(fused_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout / 2),
            nn.Linear(512, num_classes),
        )

        # ImageNet stats stored as buffers — move with model.to(device)
        self.register_buffer("_MEAN", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("_STD",  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    # ------------------------------------------------------------------
    # Frequency branch preprocessing (same pipeline as FourierClassifier)
    # ------------------------------------------------------------------

    def _to_frequency_domain(self, x: torch.Tensor) -> torch.Tensor:
        # Step 1: undo ImageNet normalization → [0, 1] pixels
        x_raw = x * self._STD + self._MEAN

        # Step 2: 2D FFT + center low frequencies + log-magnitude
        fft = torch.fft.fft2(x_raw)
        fft_shifted = torch.fft.fftshift(fft, dim=(-2, -1))
        log_mag = torch.log1p(torch.abs(fft_shifted))

        # Step 3: batch-level per-channel normalization (preserves inter-image diffs)
        b, c, h, w = log_mag.shape
        flat   = log_mag.permute(1, 0, 2, 3).reshape(c, -1)
        mean_v = flat.mean(dim=-1).view(1, c, 1, 1)
        std_v  = flat.std(dim=-1).view(1, c, 1, 1)
        spectrum = (log_mag - mean_v) / (std_v + 1e-8)

        # Step 4: re-apply ImageNet normalization for backbone compatibility
        return (spectrum - self._MEAN) / self._STD

    # ------------------------------------------------------------------

    def _extract(self, features_mod, pool_mod, x: torch.Tensor) -> torch.Tensor:
        """Run features → pool → flatten."""
        out = features_mod(x)   # (B, C, h, w)
        out = pool_mod(out)     # (B, C, 1, 1)
        return out.flatten(1)   # (B, C)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Spatial branch
        spatial_feat = self._extract(self.cnn_features, self.cnn_pool, x)

        # Frequency branch
        freq_x = self._to_frequency_domain(x)
        freq_feat = self._extract(self.fft_features, self.fft_pool, freq_x)

        # Fuse and classify
        fused = torch.cat([spatial_feat, freq_feat], dim=1)  # (B, 2*feat_dim)
        return self.classifier(fused)
