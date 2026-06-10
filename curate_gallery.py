"""
Curate a gallery folder with test images that the BEST models classify
correctly and confidently.

Picks images from the test split, runs the top models, and keeps only those
where every best model agrees with the ground-truth label above a confidence
threshold. The survivors are written to gallery/<FOLDER>/ so the web app shows
a ready-made set of "known-good" demo images.

Models are loaded ONE AT A TIME (not all together) to keep the memory peak low.
Each model scores every scanned image; the scores are combined at the end.

Usage:
    uv run python curate_gallery.py
    uv run python curate_gallery.py --folder verified --per-class 12 --min-conf 0.8
"""

import argparse
import gc
import os
import sys

import torch
import torch.nn.functional as F
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import config
from data.image_dataset import _load_hf_split
from evaluate import load_model

# Best models, by the reported test metrics (Fourier+CNN > ViT > CNN).
BEST_MODELS = ["fourier_cnn", "vit", "cnn"]

ROOT = os.path.dirname(os.path.abspath(__file__))
GALLERY_DIR = os.path.join(ROOT, "gallery")

_TRANSFORM = transforms.Compose([
    transforms.Resize((config.image_size, config.image_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _to_rgb(image):
    if not hasattr(image, "convert"):
        from PIL import Image
        image = Image.fromarray(image)
    return image.convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="verified",
                    help="Gallery subfolder to fill (default: verified)")
    ap.add_argument("--per-class", type=int, default=12,
                    help="How many REAL and FAKE images to keep (each)")
    ap.add_argument("--min-conf", type=float, default=0.80,
                    help="Min confidence each best model must reach for the true class")
    ap.add_argument("--scan", type=int, default=400,
                    help="Max test images to scan before stopping")
    args = ap.parse_args()

    out_dir = os.path.join(GALLERY_DIR, args.folder)
    os.makedirs(out_dir, exist_ok=True)

    device = config.device
    print(f"Device: {device}")

    ds = _load_hf_split("test")
    n = min(len(ds), args.scan)
    print(f"Scanning {n} test images with each best model "
          f"(loaded one at a time)...\n")

    # true_idx[i] = ground-truth class for image i
    true_idx = [
        config.real_label if ds[i]["label_text"] == "REAL" else config.fake_label
        for i in range(n)
    ]
    # conf[i] = list of (this model's) confidence for the TRUE class, per model.
    # A wrong prediction is recorded as 0.0 so it fails the min() test later.
    conf = [[] for _ in range(n)]

    for name in BEST_MODELS:
        print(f"--- scoring with {name} ---")
        model = load_model(name).to(device).eval()
        with torch.no_grad():
            for i in range(n):
                image = _to_rgb(ds[i]["image"])
                tensor = _TRANSFORM(image).unsqueeze(0).to(device)
                probs = F.softmax(model(tensor), dim=1)[0]
                pred = int(probs.argmax())
                c = float(probs[true_idx[i]]) if pred == true_idx[i] else 0.0
                conf[i].append(c)
        # Free this model before loading the next one — keeps memory peak low.
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Combine: an image qualifies if the WEAKEST best model still cleared the bar.
    scored = []
    for i in range(n):
        worst = min(conf[i])
        if worst >= args.min_conf:
            scored.append((i, worst))
    # Best-first within each class so we keep the most convincing examples.
    scored.sort(key=lambda t: t[1], reverse=True)

    kept_real, kept_fake = 0, 0
    print(f"\nSaving up to {args.per_class} REAL + {args.per_class} FAKE "
          f"(min conf across best models >= {args.min_conf})...\n")
    for i, worst in scored:
        is_real = true_idx[i] == config.real_label
        if is_real and kept_real >= args.per_class:
            continue
        if not is_real and kept_fake >= args.per_class:
            continue
        cls = "real" if is_real else "fake"
        idx = (kept_real if is_real else kept_fake) + 1
        fname = f"{cls}_{idx:02d}_conf{int(worst*100)}.jpg"
        _to_rgb(ds[i]["image"]).save(os.path.join(out_dir, fname), quality=92)
        if is_real:
            kept_real += 1
        else:
            kept_fake += 1
        print(f"  [{kept_real+kept_fake:2d}] {fname}  (min conf across best models: {worst:.3f})")
        if kept_real >= args.per_class and kept_fake >= args.per_class:
            break

    print(f"\nDone. Saved {kept_real} REAL + {kept_fake} FAKE -> gallery/{args.folder}/")
    if kept_real < args.per_class or kept_fake < args.per_class:
        print("  (not enough qualified; raise --scan or lower --min-conf for more)")


if __name__ == "__main__":
    main()
