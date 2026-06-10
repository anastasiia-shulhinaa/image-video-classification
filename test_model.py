"""
Quick inference test on a small random sample from the test split.

Usage:
    uv run python test_model.py                    # CNN, 20 samples
    uv run python test_model.py --model fourier    # Fourier model
    uv run python test_model.py --n 50             # 50 samples
    uv run python test_model.py --image path.jpg   # single image file
"""

import argparse
import os
import sys

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import config
from models import CNNClassifier, FourierClassifier

TRANSFORM = transforms.Compose([
    transforms.Resize((config.image_size, config.image_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

MODEL_CLS = {"cnn": CNNClassifier, "fourier": FourierClassifier}


def load_model(model_type: str) -> torch.nn.Module:
    ckpt = os.path.join(config.checkpoint_dir, f"{model_type}_best.pt")
    if not os.path.exists(ckpt):
        sys.exit(f"Checkpoint not found: {ckpt}\nTrain first: uv run train --model {model_type}")
    m = MODEL_CLS[model_type]()
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    m.eval()
    return m


@torch.no_grad()
def predict_image(model, image: Image.Image) -> dict:
    tensor = TRANSFORM(image.convert("RGB")).unsqueeze(0)
    probs = F.softmax(model(tensor), dim=1)[0]
    prob_real = float(probs[config.real_label])
    prob_fake = float(probs[config.fake_label])
    return {
        "label": "FAKE" if prob_fake > prob_real else "REAL",
        "confidence": round(max(prob_real, prob_fake), 4),
        "prob_real": round(prob_real, 4),
        "prob_fake": round(prob_fake, 4),
    }


def test_single(model, path: str):
    img = Image.open(path)
    r = predict_image(model, img)
    print(f"\nImage : {path}")
    print(f"Label : {r['label']}  ({r['confidence']*100:.1f}% confident)")
    print(f"Probs : REAL={r['prob_real']:.4f}  FAKE={r['prob_fake']:.4f}")


def test_dataset(model, model_type: str, n: int):
    try:
        from data.image_dataset import FaceForensicsImageDataset
    except Exception as e:
        print(f"Cannot load dataset module: {e}")
        return

    from torch.utils.data import DataLoader, Subset
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    import random

    try:
        ds = FaceForensicsImageDataset("test", TRANSFORM)
    except FileNotFoundError as e:
        print(f"\nDataset not found locally:\n  {e}")
        print("\nTo test on a single image use:\n  uv run python test_model.py --image path/to/image.jpg")
        return

    indices = random.sample(range(len(ds)), min(n, len(ds)))
    subset = Subset(ds, indices)
    loader = DataLoader(subset, batch_size=16, shuffle=False, num_workers=2)

    preds, labels, probs = [], [], []
    for imgs, lbls in loader:
        with torch.no_grad():
            logits = model(imgs)
            p = F.softmax(logits, dim=1)[:, config.fake_label]
        preds.extend(logits.argmax(1).tolist())
        labels.extend(lbls.tolist())
        probs.extend(p.tolist())

    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, pos_label=config.fake_label, zero_division=0)
    auc = roc_auc_score(labels, probs) if len(set(labels)) > 1 else float("nan")

    n_real = labels.count(config.real_label)
    n_fake = labels.count(config.fake_label)
    correct = sum(p == l for p, l in zip(preds, labels))

    print(f"\n{'='*48}")
    print(f"  Model   : {model_type.upper()}")
    print(f"  Samples : {len(labels)}  (REAL={n_real}, FAKE={n_fake})")
    print(f"  Correct : {correct}/{len(labels)}")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  F1      : {f1:.4f}")
    print(f"  ROC-AUC : {auc:.4f}")
    print(f"{'='*48}")

    print(f"\n{'IDX':>5}  {'TRUE':>5}  {'PRED':>5}  {'CONF':>6}  {'STATUS'}")
    print("-" * 40)
    label_name = {config.real_label: "REAL", config.fake_label: "FAKE"}
    for i, (lbl, pred, prob) in enumerate(zip(labels, preds, probs)):
        conf = prob if pred == config.fake_label else 1 - prob
        ok = "OK" if lbl == pred else "WRONG"
        print(f"{i:>5}  {label_name[lbl]:>5}  {label_name[pred]:>5}  {conf:>5.1%}  {ok}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["cnn", "fourier"], default="cnn")
    parser.add_argument("--n", type=int, default=20, help="Number of test samples")
    parser.add_argument("--image", type=str, default=None, help="Path to a single image")
    args = parser.parse_args()

    print(f"Loading {args.model.upper()} checkpoint...")
    model = load_model(args.model)
    print("Done.")

    if args.image:
        test_single(model, args.image)
    else:
        test_dataset(model, args.model, args.n)


if __name__ == "__main__":
    main()
