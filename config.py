import os
import torch
from dataclasses import dataclass

# All relative paths are resolved from this file's directory,
# so they work regardless of where the script is launched from.
_ROOT = os.path.dirname(os.path.abspath(__file__))


def _p(rel: str) -> str:
    return os.path.join(_ROOT, rel)


@dataclass
class Config:
    # Dataset
    image_parquet_dir: str = _p("dataset/ff-images/data")
    video_dataset_dir: str = _p("datasets/FaceForensicsC23")

    # Label convention used throughout the project
    real_label: int = 0
    fake_label: int = 1

    # In imagefolder format, HF assigns labels alphabetically by folder name.
    # 'fake'(0) < 'original'(1) → the "real" class gets index 1.
    # Verify with: python download_datasets.py --check-labels
    hf_real_class_idx: int = 1

    # Dataset splits
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # Training
    batch_size: int = 32
    num_epochs: int = 20
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    num_workers: int = 4
    seed: int = 42

    # Dataset balancing: take at most this many samples per class per split.
    # 32000 → 32k REAL + 32k FAKE = 64k balanced training set.
    # Set to None to use all data (imbalanced, 1:6).
    max_samples_per_class: int = 32000

    # Image models (CNN, Fourier)
    image_size: int = 224
    cnn_backbone: str = "efficientnet_v2_s"
    cnn_dropout: float = 0.4

    # Half-size CNN (~12.2M params, ~1.75x smaller than v2_s) for capacity comparison.
    cnn_small_backbone: str = "efficientnet_b3"

    # Vision Transformer (ViT) — size-matched to CNN backbone (~21.7M vs ~21.5M)
    vit_backbone: str = "vit_small_patch16_224"
    vit_dropout: float = 0.4

    # Video model (LSTM)
    frames_per_video: int = 16
    video_image_size: int = 112
    lstm_cnn_feature_dim: int = 2048   # ResNet50 output dim
    lstm_hidden_size: int = 256
    lstm_num_layers: int = 2
    lstm_dropout: float = 0.3

    # Dual-branch Fourier+CNN model
    fourier_cnn_backbone: str = "efficientnet_v2_s"
    fourier_cnn_dropout: float = 0.4

    # CNN+LSTM model
    cnn_lstm_backbone: str = "efficientnet_b0"   # "resnet18" or "efficientnet_b0"
    cnn_lstm_frames: int = 16                    # frames per video (10-20 recommended)
    cnn_lstm_hidden_size: int = 128
    cnn_lstm_num_layers: int = 1
    cnn_lstm_dropout: float = 0.5
    # Limit videos per class (real/fake) for faster experiments. None = use all.
    max_videos_per_class: int = 500

    # Video frame loading strategy
    # False = decode MP4 on the fly (slow, ~20-40 min/epoch)
    # True  = load pre-extracted JPEGs (fast, ~3-5 min/epoch)
    # Run preextract_frames.py once, then switch to True
    use_preextracted: bool = False
    frames_dir: str = _p("datasets/FaceForensicsC23_frames")

    # Output paths
    checkpoint_dir: str = _p("checkpoints")
    results_dir: str = _p("results")

    @property
    def device(self) -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")


config = Config()
