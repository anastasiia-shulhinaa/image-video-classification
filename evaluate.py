"""
Evaluate all trained models on the test set and print a comparison table.

Usage:
    python evaluate.py

Reads checkpoints from config.checkpoint_dir.
Saves per-model JSON results and raw predictions to config.results_dir.
"""

import json
import os

import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from config import config
from data.image_dataset import FaceForensicsImageDataset
from data.video_dataset import FaceForensicsVideoDataset
from data.hf_video_dataset import FaceForensicsHFVideoDataset
from models import (
    CNNClassifier,
    CnnLstmClassifier,
    FourierClassifier,
    FourierCNNClassifier,
    LSTMClassifier,
    ViTClassifier,
)

# Models that operate on a single still image (224x224). Everything else is a
# video model that needs a temporal sequence of frames.
IMAGE_MODELS = ("cnn", "cnn_small", "fourier", "fourier_cnn", "vit")

# Full evaluation order. Missing checkpoints are skipped automatically.
ALL_MODELS = ("cnn", "cnn_small", "fourier", "fourier_cnn", "vit", "cnn_lstm", "lstm")


def _test_transform(size: int):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def load_model(model_type: str) -> torch.nn.Module:
    ckpt = os.path.join(config.checkpoint_dir, f"{model_type}_best.pt")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}. Train first.")

    if model_type == "cnn":
        model = CNNClassifier(backbone=config.cnn_backbone, dropout=config.cnn_dropout)
    elif model_type == "cnn_small":
        model = CNNClassifier(backbone=config.cnn_small_backbone, dropout=config.cnn_dropout)
    elif model_type == "fourier":
        model = FourierClassifier()
    elif model_type == "fourier_cnn":
        model = FourierCNNClassifier(
            backbone=config.fourier_cnn_backbone,
            dropout=config.fourier_cnn_dropout,
        )
    elif model_type == "vit":
        # pretrained=False — we load our own fine-tuned weights, no download needed.
        model = ViTClassifier(
            backbone=config.vit_backbone, dropout=config.vit_dropout, pretrained=False
        )
    elif model_type == "cnn_lstm":
        model = CnnLstmClassifier(
            backbone=config.cnn_lstm_backbone,
            hidden_size=config.cnn_lstm_hidden_size,
            num_layers=config.cnn_lstm_num_layers,
            dropout=config.cnn_lstm_dropout,
        )
    elif model_type == "lstm":
        model = LSTMClassifier(
            feature_dim=config.lstm_cnn_feature_dim,
            hidden_size=config.lstm_hidden_size,
            num_layers=config.lstm_num_layers,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return model


@torch.no_grad()
def evaluate_model(model_type: str, device: torch.device) -> dict:
    model = load_model(model_type).to(device)
    model.eval()

    if model_type in IMAGE_MODELS:
        ds = FaceForensicsImageDataset("test", _test_transform(config.image_size))
    elif model_type == "cnn_lstm":
        ds = FaceForensicsHFVideoDataset(
            "test", _test_transform(config.video_image_size),
            frames_per_video=config.cnn_lstm_frames,
            max_per_class=config.max_videos_per_class,
        )
    else:  # lstm — plain video dataset
        ds = FaceForensicsVideoDataset("test", _test_transform(config.video_image_size))

    loader = DataLoader(
        ds, batch_size=16, shuffle=False,
        num_workers=config.num_workers, pin_memory=True,
    )

    preds_all, labels_all, probs_all = [], [], []

    for inputs, labels in tqdm(loader, desc=f"  {model_type}", leave=False):
        inputs = inputs.to(device)
        logits = model(inputs)
        probs = torch.softmax(logits, 1)[:, config.fake_label]
        preds_all.extend(logits.argmax(1).cpu().tolist())
        labels_all.extend(labels.tolist())
        probs_all.extend(probs.cpu().tolist())

    acc = accuracy_score(labels_all, preds_all)
    f1 = f1_score(labels_all, preds_all, pos_label=config.fake_label, zero_division=0)
    auc = roc_auc_score(labels_all, probs_all) if len(set(labels_all)) > 1 else 0.0
    cm = confusion_matrix(labels_all, preds_all).tolist()

    return {
        "model": model_type,
        "accuracy": round(acc, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4),
        "confusion_matrix": cm,
        # Raw arrays needed for ROC curve plotting in compare_results.py
        "_raw": {
            "true_labels": labels_all,
            "probabilities": probs_all,
        },
    }


def main():
    device = config.device
    os.makedirs(config.results_dir, exist_ok=True)

    all_results = {}

    for model_type in ALL_MODELS:
        ckpt = os.path.join(config.checkpoint_dir, f"{model_type}_best.pt")
        if not os.path.exists(ckpt):
            print(f"[skip] {model_type}: no checkpoint at {ckpt}")
            continue

        print(f"\n--- {model_type.upper()} ---")
        try:
            r = evaluate_model(model_type, device)
        except Exception as e:
            # e.g. video models whose dataset can't be fetched — skip, don't crash
            # the whole run, so the comparison table for the other models is still saved.
            print(f"[skip] {model_type}: evaluation failed — {type(e).__name__}: {e}")
            continue
        all_results[model_type] = r

        print(f"  Accuracy  : {r['accuracy']:.4f}")
        print(f"  F1 Score  : {r['f1_score']:.4f}")
        print(f"  ROC-AUC   : {r['roc_auc']:.4f}")
        print(f"  Confusion : {r['confusion_matrix']}")

        # Save compact results (no raw arrays)
        compact = {k: v for k, v in r.items() if k != "_raw"}
        with open(os.path.join(config.results_dir, f"{model_type}_results.json"), "w") as f:
            json.dump(compact, f, indent=2)

        # Save raw predictions separately (needed for ROC curve plots)
        raw = {"model": model_type, "roc_auc": r["roc_auc"], **r["_raw"]}
        with open(os.path.join(config.results_dir, f"{model_type}_raw.json"), "w") as f:
            json.dump(raw, f)

    if not all_results:
        print("No models evaluated. Train at least one model first.")
        return

    # Summary table
    print("\n" + "=" * 54)
    print(f"{'Model':<10} {'Accuracy':>10} {'F1 Score':>10} {'ROC-AUC':>10}")
    print("-" * 54)
    for name, r in all_results.items():
        print(
            f"{name.upper():<10} {r['accuracy']:>10.4f} "
            f"{r['f1_score']:>10.4f} {r['roc_auc']:>10.4f}"
        )
    print("=" * 54)

    # Save combined comparison file (used by compare_results.py)
    combined = {k: {m: v for m, v in r.items() if m != "_raw"} for k, r in all_results.items()}
    with open(os.path.join(config.results_dir, "comparison.json"), "w") as f:
        json.dump(combined, f, indent=2)

    print(f"\nResults saved to '{config.results_dir}/'")


if __name__ == "__main__":
    main()
