"""
FaceForensicsHFVideoDataset — streams individual videos from the HuggingFace
bitmind/FaceForensicsC23 ZIP archive via HTTP range requests.

No need to download the full 17 GB ZIP. Each video (~3–8 MB) is fetched on
first access and cached locally. Subsequent epochs read from the cache.

ZIP structure (inside FaceForensics++_C23.zip):
  FaceForensics++_C23/real/<NNN>.mp4          — 1 000 real videos
  FaceForensics++_C23/fake/<Category>/<>.mp4  — 6 000 fake videos
"""

import itertools
import os
import tempfile

import cv2
import fsspec
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from config import config

_REPO_ID = "bitmind/FaceForensicsC23"
_COMMIT  = "d8b51023ad41c6620ac70677d3145a1f418417ab"
_ZIP_SUFFIX = f"::hf://datasets/{_REPO_ID}@{_COMMIT}/FaceForensics++_C23.zip"


def _zip_url(inner_path: str) -> str:
    return f"zip://{inner_path}{_ZIP_SUFFIX}"


def _load_index(max_per_class: int | None = None):
    """
    Parse the HF parquet (122 KB) to build a list of (fsspec_url, label) pairs.
    Applies max_per_class before returning.
    """
    from datasets import load_dataset

    ds = load_dataset(_REPO_ID, streaming=True, split="train")

    real_entries, fake_entries = [], []

    for _, ex in itertools.islice(ds._ex_iterable, 7010):
        raw = ex["video"]
        # Strip the suffix added by HF datasets; keep only the zip:// path
        inner = raw.split("::")[0].replace("zip://", "")
        # inner is like: FaceForensics++_C23/real/000.mp4
        #             or: FaceForensics++_C23/fake/Deepfakes/xxx.mp4
        parts = inner.split("/")
        # parts[1] is "real" or "fake"
        if parts[1] == "real":
            real_entries.append((_zip_url(inner), config.real_label))
        elif parts[1] == "fake":
            fake_entries.append((_zip_url(inner), config.fake_label))

    if max_per_class is not None:
        rng = np.random.default_rng(42)

        def _pick(lst):
            if len(lst) <= max_per_class:
                return lst
            idx = rng.choice(len(lst), size=max_per_class, replace=False)
            return [lst[i] for i in sorted(idx)]

        real_entries = _pick(real_entries)
        fake_entries = _pick(fake_entries)

    return real_entries + fake_entries


def _cache_path(cache_dir: str, url: str) -> str:
    """Derive a stable local cache path from the zip:// URL."""
    # url = zip://FaceForensics++_C23/real/000.mp4::hf://...
    inner = url.split("::")[0].replace("zip://", "")
    # inner = FaceForensics++_C23/real/000.mp4
    # Strip the top-level zip root: real/000.mp4  or  fake/Deepfakes/xxx.mp4
    parts = inner.split("/", 1)
    rel = parts[1] if len(parts) > 1 else inner
    return os.path.join(cache_dir, rel)


def _fetch_to_cache(url: str, dest: str) -> None:
    """Download one video from the HF ZIP via fsspec range requests."""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with fsspec.open(url, "rb") as src:
        data = src.read()
    with open(dest, "wb") as f:
        f.write(data)


class FaceForensicsHFVideoDataset(Dataset):
    """
    Streams FaceForensicsC23 videos directly from HuggingFace without
    downloading the full 17 GB archive.

    First access: video is fetched (~3–8 MB each) and saved to cache_dir.
    Subsequent accesses: served from local cache (fast).

    With max_per_class=500 the total cache footprint is ~500 real + 500 fake
    videos ≈ 3–5 GB depending on video length.

    Input per sample: (T, 3, H, W) tensor  +  int label
    """

    def __init__(
        self,
        mode: str = "train",
        transform=None,
        frames_per_video: int = None,
        max_per_class: int = None,
        cache_dir: str = None,
    ):
        assert mode in ("train", "val", "test"), f"Unknown mode: {mode}"

        self.frames_per_video = frames_per_video or config.cnn_lstm_frames
        self.transform = transform
        self.cache_dir = cache_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "datasets", "FaceForensicsC23_cache",
        )

        print(f"Loading HF video index (max_per_class={max_per_class})...")
        all_entries = _load_index(max_per_class)

        # Deterministic train/val/test split
        n = len(all_entries)
        rng = np.random.default_rng(config.seed)
        perm = rng.permutation(n)

        val_n  = int(n * config.val_ratio)
        test_n = int(n * config.test_ratio)

        if mode == "val":
            idx = perm[:val_n]
        elif mode == "test":
            idx = perm[val_n: val_n + test_n]
        else:
            idx = perm[val_n + test_n:]

        self.entries = [all_entries[i] for i in idx]  # [(url, label), ...]

        n_real = sum(1 for _, l in self.entries if l == config.real_label)
        n_fake = len(self.entries) - n_real
        total  = len(self.entries)
        print(f"[{mode}] {total} videos — REAL: {n_real}  FAKE: {n_fake}")

        # Class weights for weighted loss / sampler
        self.class_weights = torch.tensor(
            [total / (2 * max(n_real, 1)), total / (2 * max(n_fake, 1))],
            dtype=torch.float32,
        )

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        url, label = self.entries[idx]

        local = _cache_path(self.cache_dir, url)
        if not os.path.exists(local):
            _fetch_to_cache(url, local)

        frames = self._extract_frames(local)
        return frames, label

    def _extract_frames(self, path: str) -> torch.Tensor:
        h = config.video_image_size
        T = self.frames_per_video
        empty = torch.zeros(T, 3, h, h)

        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            cap.release()
            return empty

        indices = np.linspace(0, total - 1, T, dtype=int)
        frames = []
        for fi in indices:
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
