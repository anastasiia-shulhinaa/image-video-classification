import torch
import torch.nn as nn
import torchvision.models as tvm


class FourierClassifier(nn.Module):
    """
    Converts images to log-magnitude FFT spectrum, then classifies with EfficientNetV2-S.

    GAN-based deepfake generators introduce periodic checkerboard patterns that are
    invisible in the spatial domain but appear as bright spots in the frequency spectrum.
    This model exploits those artifacts.

    Same backbone as CNNClassifier (EfficientNetV2-S) for fair comparison —
    the only difference is the input modality (frequency vs spatial domain).

    Input : (B, 3, 224, 224) — normalized RGB image (spatial domain)
    Output: (B, 2)            — logits for [real, fake]
    """

    def __init__(self, num_classes: int = 2, dropout: float = 0.4):
        super().__init__()
        self.backbone = tvm.efficientnet_v2_s(
            weights=tvm.EfficientNet_V2_S_Weights.IMAGENET1K_V1
        )

        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier[1] = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

        # Registered as buffers — move automatically with model.to(device)
        self.register_buffer('_MEAN', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('_STD',  torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def to_frequency_domain(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, H, W) — ImageNet-normalized image from the dataloader.

        Pipeline:
          1. Undo ImageNet normalization → pixels in [0, 1]
          2. FFT → log-magnitude spectrum
          3. Per-channel batch normalization — preserves inter-image magnitude differences
          4. Re-apply ImageNet normalization so the backbone sees expected statistics
        """
        # Step 1: back to [0, 1] pixels
        x_raw = x * self._STD + self._MEAN

        # Step 2: FFT
        fft = torch.fft.fft2(x_raw)
        fft_shifted = torch.fft.fftshift(fft, dim=(-2, -1))
        log_mag = torch.log1p(torch.abs(fft_shifted))

        # Step 3: normalize per channel across the whole batch — (B, H, W) per channel.
        # Unlike per-image min-max, this preserves inter-image magnitude differences,
        # which are the primary signal distinguishing real from GAN frequency spectra.
        b, c, h, w = log_mag.shape
        flat   = log_mag.permute(1, 0, 2, 3).reshape(c, -1)  # (C, B*H*W)
        mean_v = flat.mean(dim=-1).view(1, c, 1, 1)
        std_v  = flat.std(dim=-1).view(1, c, 1, 1)
        spectrum = (log_mag - mean_v) / (std_v + 1e-8)

        # Step 4: re-normalize for backbone
        return (spectrum - self._MEAN) / self._STD

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        freq_x = self.to_frequency_domain(x)
        return self.backbone(freq_x)