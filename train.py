"""
Unified training script for all three deepfake detection approaches.

Usage:
    python train.py --model cnn       [--epochs 20] [--lr 1e-4] [--batch_size 32]
    python train.py --model cnn_small [--epochs 20] [--lr 1e-4] [--batch_size 32]
    python train.py --model fourier   [--epochs 20] [--lr 1e-4] [--batch_size 32]
    python train.py --model vit       [--epochs 20] [--lr 1e-4] [--batch_size 32]
    python train.py --model lstm      [--epochs 20] [--lr 1e-4] [--batch_size 8]

Note: For LSTM use --batch_size 8 due to (B, T, C, H, W) memory requirements.
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from config import config
from data.image_dataset import FaceForensicsImageDataset
from data.video_dataset import FaceForensicsVideoDataset
from data.hf_video_dataset import FaceForensicsHFVideoDataset
from models import CNNClassifier, CnnLstmClassifier, FourierClassifier, FourierCNNClassifier, LSTMClassifier, ViTClassifier


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------

def image_transform(mode: str):
    mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    if mode == "train":
        return transforms.Compose([
            transforms.Resize((config.image_size, config.image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
        ])
    return transforms.Compose([
        transforms.Resize((config.image_size, config.image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def video_transform(mode: str):
    h = config.video_image_size
    base = [
        transforms.Resize((h, h)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
    if mode == "train":
        base = [
            transforms.Resize((h, h)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    return transforms.Compose(base)


# ---------------------------------------------------------------------------
# One epoch helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, preds_all, labels_all, probs_all = 0.0, [], [], []

    for inputs, labels in tqdm(loader, desc="  val  ", leave=False):
        inputs, labels = inputs.to(device), labels.to(device)
        logits = model(inputs)
        total_loss += criterion(logits, labels).item()

        probs_all.extend(torch.softmax(logits, 1)[:, config.fake_label].cpu().numpy())
        preds_all.extend(logits.argmax(1).cpu().numpy())
        labels_all.extend(labels.cpu().numpy())

    acc = accuracy_score(labels_all, preds_all)
    f1 = f1_score(labels_all, preds_all, pos_label=config.fake_label, zero_division=0)
    auc = roc_auc_score(labels_all, probs_all) if len(set(labels_all)) > 1 else 0.0
    return total_loss / len(loader), acc, f1, auc


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def build_datasets_and_model(model_type: str, batch_size: int):
    if model_type in ("cnn", "cnn_small", "fourier", "fourier_cnn", "vit"):
        train_ds = FaceForensicsImageDataset("train", image_transform("train"))
        val_ds   = FaceForensicsImageDataset("val",   image_transform("val"))
        if model_type == "cnn":
            model = CNNClassifier(backbone=config.cnn_backbone, dropout=config.cnn_dropout)
        elif model_type == "cnn_small":
            model = CNNClassifier(backbone=config.cnn_small_backbone, dropout=config.cnn_dropout)
        elif model_type == "vit":
            model = ViTClassifier(backbone=config.vit_backbone, dropout=config.vit_dropout)
        elif model_type == "fourier_cnn":
            model = FourierCNNClassifier(
                backbone=config.fourier_cnn_backbone,
                dropout=config.fourier_cnn_dropout,
            )
        else:
            model = FourierClassifier()
    elif model_type == "cnn_lstm":
        train_ds = FaceForensicsHFVideoDataset(
            "train", video_transform("train"),
            frames_per_video=config.cnn_lstm_frames,
            max_per_class=config.max_videos_per_class,
        )
        val_ds = FaceForensicsHFVideoDataset(
            "val", video_transform("val"),
            frames_per_video=config.cnn_lstm_frames,
            max_per_class=config.max_videos_per_class,
        )
        model = CnnLstmClassifier(
            backbone=config.cnn_lstm_backbone,
            hidden_size=config.cnn_lstm_hidden_size,
            num_layers=config.cnn_lstm_num_layers,
            dropout=config.cnn_lstm_dropout,
        )
    else:
        train_ds = FaceForensicsVideoDataset("train", video_transform("train"))
        val_ds   = FaceForensicsVideoDataset("val",   video_transform("val"))
        model = LSTMClassifier(
            feature_dim=config.lstm_cnn_feature_dim,
            hidden_size=config.lstm_hidden_size,
            num_layers=config.lstm_num_layers,
            dropout=config.lstm_dropout,
        )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size,
        shuffle=True, num_workers=config.num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size,
        shuffle=False, num_workers=config.num_workers, pin_memory=True,
    )
    return train_loader, val_loader, model


def train(model_type: str, epochs: int, lr: float, batch_size: int, patience: int = 5):
    device = config.device
    os.makedirs(config.checkpoint_dir, exist_ok=True)
    os.makedirs(config.results_dir, exist_ok=True)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    backbone_info = ""
    if model_type == "cnn":
        backbone_info = f" ({config.cnn_backbone})"
    elif model_type == "cnn_small":
        backbone_info = f" ({config.cnn_small_backbone})"
    elif model_type == "vit":
        backbone_info = f" ({config.vit_backbone})"
    elif model_type == "cnn_lstm":
        backbone_info = f" ({config.cnn_lstm_backbone}, frozen + LSTM)"
    elif model_type == "fourier_cnn":
        backbone_info = f" ({config.fourier_cnn_backbone}, dual-branch)"

    if model_type in ("cnn", "cnn_small", "vit"):
        lr_info = f"LR backbone: {lr*0.1:.0e}  LR head: {lr:.0e}"
    elif model_type in ("fourier", "fourier_cnn"):
        lr_info = f"LR backbone: {lr*0.5:.0e}  LR head: {lr:.0e}"
    else:
        lr_info = f"LR: {lr:.0e} (uniform)"
    print(f"\n{'='*60}")
    print(f"  Model   : {model_type.upper()}{backbone_info}")
    print(f"  Epochs  : {epochs}  {lr_info}")
    print(f"  Batch   : {batch_size}  Patience: {patience}  WD: 1e-4")
    print(f"  Device  : {device}")
    print(f"{'='*60}")

    train_loader, val_loader, model = build_datasets_and_model(
        model_type, batch_size
    )

    model = model.to(device)
    # No class_weights needed — WeightedRandomSampler already balances batches.
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # CNN: differential LR — backbone 10x lower to preserve ImageNet features.
    # Fourier: backbone 5x lower than head.
    # CNN+LSTM: last CNN block 10x lower than LSTM+head; frozen layers have no grad.
    # plain LSTM: uniform LR — CNN feature extractor is fully frozen.
    if model_type == "cnn_lstm":
        param_groups = [
            {"params": filter(lambda p: p.requires_grad, model.extractor.parameters()),
             "lr": lr * 0.1},
            {"params": model.classifier.parameters(), "lr": lr},
        ]
    elif model_type in ("cnn", "cnn_small") and hasattr(model, "backbone"):
        param_groups = [
            {"params": model.backbone.features.parameters(), "lr": lr * 0.1},
            {"params": model.backbone.classifier.parameters(), "lr": lr},
        ]
    elif model_type == "vit" and hasattr(model, "backbone"):
        # Differential LR — backbone 10x lower to preserve pretrained ImageNet
        # attention weights; the new head trains at full LR. Same strategy as CNN.
        param_groups = [
            {"params": model.backbone.parameters(), "lr": lr * 0.1},
            {"params": model.head.parameters(), "lr": lr},
        ]
    elif model_type == "fourier_cnn":
        # Both CNN and FFT branches use lr*0.5 for backbone features;
        # the fusion classifier (shared head) gets full LR.
        param_groups = [
            {"params": model.cnn_features.parameters(), "lr": lr * 0.5},
            {"params": model.fft_features.parameters(), "lr": lr * 0.5},
            {"params": model.classifier.parameters(), "lr": lr},
        ]
    elif model_type == "fourier" and hasattr(model, "backbone"):
        # Backbone LR is lower than head: pretrained features partially transfer
        # even on FFT input, so they should be adjusted gently, not overwritten.
        param_groups = [
            {"params": model.backbone.features.parameters(), "lr": lr * 0.5},
            {"params": model.backbone.classifier.parameters(), "lr": lr},
        ]
    else:
        param_groups = [{"params": filter(lambda p: p.requires_grad, model.parameters()), "lr": lr}]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    if model_type == "fourier":
        _warmup = 3
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=0.1, end_factor=1.0, total_iters=_warmup
                ),
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=max(1, epochs - _warmup)
                ),
            ],
            milestones=[_warmup],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_f1, no_improve, history = 0.0, 0, []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, preds_all, labels_all = 0.0, [], []
        for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch:02d}/{epochs} train", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
            preds_all.extend(logits.detach().argmax(1).cpu().numpy())
            labels_all.extend(labels.cpu().numpy())
        train_loss = total_loss / len(train_loader)
        train_acc = accuracy_score(labels_all, preds_all)

        val_loss, val_acc, val_f1, val_auc = eval_epoch(model, val_loader, criterion, device)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 5),
            "val_acc": round(val_acc, 4),
            "val_f1": round(val_f1, 4),
            "val_auc": round(val_auc, 4),
        }
        history.append(row)

        marker = ""
        if val_f1 > best_f1:
            best_f1 = val_f1
            no_improve = 0
            torch.save(
                model.state_dict(),
                os.path.join(config.checkpoint_dir, f"{model_type}_best.pt"),
            )
            marker = "  ← best"
        else:
            no_improve += 1

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.4f} F1 {val_f1:.4f} AUC {val_auc:.4f}"
            + marker
        )

        if no_improve >= patience:
            print(f"\nEarly stopping: val F1 did not improve for {patience} epochs.")
            break

    with open(os.path.join(config.results_dir, f"{model_type}_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nDone. Best Val F1: {best_f1:.4f}")
    print(f"Checkpoint: {config.checkpoint_dir}/{model_type}_best.pt")


# ---------------------------------------------------------------------------
# CLI  (called both by `if __name__` and by the uv [project.scripts] entry point)
# ---------------------------------------------------------------------------

def main_cli():
    parser = argparse.ArgumentParser(description="Train a deepfake detection model")
    parser.add_argument(
        "--model", choices=["cnn", "cnn_small", "fourier", "fourier_cnn", "lstm", "vit", "cnn_lstm"], required=True,
        help="Which model to train"
    )
    parser.add_argument("--epochs", type=int, default=config.num_epochs)
    parser.add_argument("--lr", type=float, default=config.learning_rate)
    parser.add_argument(
        "--batch_size", type=int, default=config.batch_size,
        help="Use 8–16 for LSTM (memory-intensive)"
    )
    parser.add_argument("--patience", type=int, default=5,
        help="Early stopping: stop if val F1 doesn't improve for N epochs")
    args = parser.parse_args()
    train(args.model, args.epochs, args.lr, args.batch_size, args.patience)


if __name__ == "__main__":
    main_cli()