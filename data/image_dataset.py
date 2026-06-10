import glob
import os

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

from config import config


def _load_hf_split(split: str):
    """
    Load a split from local parquet files.

    If config.max_samples_per_class is set, balances the split to at most
    that many samples per class (REAL / FAKE), drawn equally from all fake
    categories so the model sees diverse manipulations.
    """
    from datasets import load_dataset, concatenate_datasets

    pattern = os.path.join(config.image_parquet_dir, f"{split}-*.parquet")
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(
            f"No parquet files found for split '{split}' at {pattern}\n"
            f"Expected files like: {split}-00000-of-00001.parquet"
        )
    ds = load_dataset("parquet", data_files={split: files}, split=split)

    if config.max_samples_per_class is None:
        return ds

    # Split into REAL / FAKE, then subsample each to max_samples_per_class.
    ds_real = ds.filter(lambda x: x["label_text"] == "REAL", num_proc=4)
    ds_fake = ds.filter(lambda x: x["label_text"] == "FAKE", num_proc=4)

    n_real = min(len(ds_real), config.max_samples_per_class)
    n_fake = min(len(ds_fake), config.max_samples_per_class)

    ds_real = ds_real.shuffle(seed=42).select(range(n_real))
    ds_fake = ds_fake.shuffle(seed=42).select(range(n_fake))

    balanced = concatenate_datasets([ds_real, ds_fake]).shuffle(seed=42)
    return balanced


class FaceForensicsImageDataset(Dataset):
    """
    Loads FaceForensics++ images from local parquet files.

    Labels: 0 = REAL, 1 = FAKE  (matches config.real_label / config.fake_label)

    Parquet files are memory-mapped — the full dataset is NOT loaded into RAM.
    Images are decoded on-the-fly per batch.

    Splits: train / val (→ validation parquet) / test
    """

    _split_map = {"train": "train", "val": "validation", "test": "test"}

    def __init__(self, mode: str = "train", transform=None):
        assert mode in ("train", "val", "test"), f"Unknown mode: {mode}"

        hf_split = self._split_map[mode]
        self.ds = _load_hf_split(hf_split)
        self.transform = transform

        # Use label_text ("REAL"/"FAKE") as ground truth — the numeric parquet
        # label has the opposite convention from ours (parquet: 0=FAKE, 1=REAL).
        label_texts = self.ds["label_text"]
        n_real = sum(1 for t in label_texts if t == "REAL")
        n_fake = len(self.ds) - n_real
        total = len(self.ds)
        print(f"[{mode}] {total} samples — REAL: {n_real}  FAKE: {n_fake}  ratio 1:{n_fake//max(n_real,1)}")

        # Per-sample weights for WeightedRandomSampler (balances batches to ~50/50).
        # Inverse-frequency weighting: rare class gets higher weight.
        w_real = total / (2 * max(n_real, 1))
        w_fake = total / (2 * max(n_fake, 1))
        self.sample_weights = torch.tensor(
            [w_real if t == "REAL" else w_fake for t in label_texts],
            dtype=torch.float32,
        )

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int):
        item = self.ds[idx]
        image = item["image"]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        image = image.convert("RGB")

        if self.transform:
            image = self.transform(image)

        # Convert label_text → our int convention (real=0, fake=1)
        label = config.real_label if item["label_text"] == "REAL" else config.fake_label
        return image, label
