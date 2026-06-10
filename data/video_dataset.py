import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

from config import config

# Folder names as they appear inside the downloaded dataset directory
FAKE_FOLDERS = {
    "DeepFakeDetection",
    "Deepfakes",
    "Face2Face",
    "FaceShifter",
    "FaceSwap",
    "NeuralTextures",
}
REAL_FOLDER = "Real"


def build_video_list(dataset_dir: str):
    """Scan dataset_dir and return (video_paths, labels) lists."""
    video_paths, labels = [], []

    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(
            f"Video dataset directory not found: {dataset_dir}\n"
            "Download it first: uv run setup-ds --videos"
        )

    for folder in sorted(os.listdir(dataset_dir)):
        folder_path = os.path.join(dataset_dir, folder)
        if not os.path.isdir(folder_path):
            continue

        if folder == REAL_FOLDER:
            label = config.real_label
        elif folder in FAKE_FOLDERS:
            label = config.fake_label
        else:
            continue

        for fname in sorted(os.listdir(folder_path)):
            if fname.lower().endswith((".mp4", ".avi", ".mov")):
                video_paths.append(os.path.join(folder_path, fname))
                labels.append(label)

    return video_paths, labels


def _limit_per_class(paths, labels, max_per_class: int):
    """Keep at most max_per_class samples per label value (deterministic, seed=42)."""
    rng = np.random.default_rng(42)
    real_idx = [i for i, l in enumerate(labels) if l == config.real_label]
    fake_idx = [i for i, l in enumerate(labels) if l == config.fake_label]

    def _pick(idx):
        if len(idx) <= max_per_class:
            return idx
        chosen = rng.choice(len(idx), size=max_per_class, replace=False)
        return [idx[c] for c in chosen]

    kept = sorted(_pick(real_idx) + _pick(fake_idx))
    return [paths[i] for i in kept], [labels[i] for i in kept]


def build_frames_list(frames_dir: str):
    """
    Scan a pre-extracted frames directory (produced by preextract_frames.py).
    Structure: frames_dir/<ClassName>/<video_stem>/frame_XX.jpg
    Returns (frame_dirs, labels) where each frame_dir contains 16 JPEG files.
    """
    frame_dirs, labels = [], []

    if not os.path.isdir(frames_dir):
        raise FileNotFoundError(
            f"Pre-extracted frames directory not found: {frames_dir}\n"
            "Run: uv run python preextract_frames.py"
        )

    for folder in sorted(os.listdir(frames_dir)):
        folder_path = os.path.join(frames_dir, folder)
        if not os.path.isdir(folder_path):
            continue

        if folder == REAL_FOLDER:
            label = config.real_label
        elif folder in FAKE_FOLDERS:
            label = config.fake_label
        else:
            continue

        for video_stem in sorted(os.listdir(folder_path)):
            video_dir = os.path.join(folder_path, video_stem)
            if os.path.isdir(video_dir):
                frame_dirs.append(video_dir)
                labels.append(label)

    return frame_dirs, labels


class FaceForensicsVideoDataset(Dataset):
    """
    Loads FaceForensicsC23 videos from a local directory.

    Two modes:
      - MP4 on-the-fly  (slow, ~20-40 min/epoch):  set config.use_preextracted = False
      - Pre-extracted JPEG frames (fast, ~3-5 min/epoch): run preextract_frames.py first,
        then set config.use_preextracted = True

    Each sample returns a tensor of shape (frames_per_video, 3, H, W) and a label.

    The dataset is imbalanced (6000 fake vs 1000 real).
    Use `dataset.class_weights` with CrossEntropyLoss to compensate.

    max_per_class: if set, limits the number of videos per class (real/fake) before
    splitting into train/val/test. Useful for fast experiments on a subset.
    """

    def __init__(self, mode: str = "train", transform=None,
                 frames_per_video: int = None, max_per_class: int = None):
        assert mode in ("train", "val", "test"), f"Unknown mode: {mode}"

        self.frames_per_video = frames_per_video or config.frames_per_video
        self.use_preextracted = config.use_preextracted
        if self.use_preextracted:
            all_paths, all_labels = build_frames_list(config.frames_dir)
        else:
            all_paths, all_labels = build_video_list(config.video_dataset_dir)

        # Balance / subsample per class before splitting
        if max_per_class is not None:
            all_paths, all_labels = _limit_per_class(all_paths, all_labels, max_per_class)

        n = len(all_paths)
        rng = np.random.default_rng(config.seed)
        perm = rng.permutation(n)

        val_n = int(n * config.val_ratio)
        test_n = int(n * config.test_ratio)

        if mode == "val":
            idx = perm[:val_n]
        elif mode == "test":
            idx = perm[val_n : val_n + test_n]
        else:
            idx = perm[val_n + test_n :]

        self.paths = [all_paths[i] for i in idx]
        self.labels = [all_labels[i] for i in idx]
        self.transform = transform

        # Class weights for imbalanced dataset (real=0, fake=1)
        n_real = sum(1 for l in self.labels if l == config.real_label)
        n_fake = len(self.labels) - n_real
        total = len(self.labels)
        self.class_weights = torch.tensor(
            [
                total / (2 * max(n_real, 1)),
                total / (2 * max(n_fake, 1)),
            ],
            dtype=torch.float32,
        )

    # ------------------------------------------------------------------
    # Frame loading helpers
    # ------------------------------------------------------------------

    def _load_preextracted(self, frame_dir: str) -> torch.Tensor:
        h = config.video_image_size
        T = self.frames_per_video
        jpgs = sorted(
            f for f in os.listdir(frame_dir) if f.endswith(".jpg")
        )

        # Uniformly sample T frames from available JPEGs
        if len(jpgs) >= T:
            indices = np.linspace(0, len(jpgs) - 1, T, dtype=int)
            jpgs = [jpgs[i] for i in indices]
        # else: use all available and pad below

        frames = []
        for fname in jpgs:
            img = Image.open(os.path.join(frame_dir, fname)).convert("RGB")
            if self.transform:
                img = self.transform(img)
            frames.append(img)

        while len(frames) < T:
            frames.append(torch.zeros(3, h, h))

        return torch.stack(frames)

    def _extract_from_video(self, path: str) -> torch.Tensor:
        h = config.video_image_size
        T = self.frames_per_video
        empty = torch.zeros(T, 3, h, h)

        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            return empty

        frame_indices = np.linspace(0, total - 1, T, dtype=int)
        frames = []

        for fi in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ret, frame = cap.read()
            if not ret:
                frames.append(torch.zeros(3, h, h))
                continue
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame)
            if self.transform:
                img = self.transform(img)
            frames.append(img)

        cap.release()
        return torch.stack(frames) if frames else empty

    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        if self.use_preextracted:
            frames = self._load_preextracted(path)
        else:
            frames = self._extract_from_video(path)
        return frames, self.labels[idx]
