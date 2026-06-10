"""
Quick sanity-check of the CNN+LSTM video model on a couple of test videos.

Extracts `config.cnn_lstm_frames` uniformly-spaced frames from each video,
runs the CNN+LSTM checkpoint, and prints the verdict next to the true label.

Usage:
    # default: pick one REAL and one FAKE video from the local cache
    uv run python test_video.py

    # or pass explicit paths
    uv run python test_video.py path/to/a.mp4 path/to/b.mp4
"""

import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import config
from models import CnnLstmClassifier

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "datasets", "FaceForensicsC23_cache")

_TRANSFORM = transforms.Compose([
    transforms.Resize((config.video_image_size, config.video_image_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def extract_frames(path: str, num_frames: int) -> torch.Tensor:
    """Return a (T, 3, H, W) tensor of uniformly-sampled, preprocessed frames."""
    h = config.video_image_size
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise ValueError(f"Cannot read frames from {path}")

    indices = np.linspace(0, total - 1, num_frames, dtype=int)
    frames = []
    for fi in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ret, frame = cap.read()
        if not ret:
            frames.append(torch.zeros(3, h, h))
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(_TRANSFORM(Image.fromarray(frame)))
    cap.release()
    return torch.stack(frames)


def load_model() -> torch.nn.Module:
    ckpt = os.path.join(config.checkpoint_dir, "cnn_lstm_best.pt")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    model = CnnLstmClassifier(
        backbone=config.cnn_lstm_backbone,
        hidden_size=config.cnn_lstm_hidden_size,
        num_layers=config.cnn_lstm_num_layers,
        dropout=config.cnn_lstm_dropout,
    )
    state = torch.load(ckpt, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def predict(model: torch.nn.Module, path: str) -> dict:
    frames = extract_frames(path, config.cnn_lstm_frames)  # (T, 3, H, W)
    logits = model(frames.unsqueeze(0))                    # (1, 2)
    probs = F.softmax(logits, dim=1)[0]
    prob_real = float(probs[config.real_label])
    prob_fake = float(probs[config.fake_label])
    return {
        "label": "FAKE" if prob_fake > prob_real else "REAL",
        "prob_real": prob_real,
        "prob_fake": prob_fake,
    }


def _first_cached(subdir: str) -> str | None:
    base = os.path.join(CACHE_DIR, subdir)
    for root, _, files in os.walk(base):
        for f in sorted(files):
            if f.lower().endswith((".mp4", ".avi", ".mov")):
                return os.path.join(root, f)
    return None


def main():
    paths = sys.argv[1:]
    truths = []  # known true label per path, or None

    if not paths:
        real = _first_cached("real")
        fake = _first_cached("fake")
        if real:
            paths.append(real); truths.append("REAL")
        if fake:
            paths.append(fake); truths.append("FAKE")
        if not paths:
            print(f"No cached videos found under {CACHE_DIR}. "
                  "Pass video paths as arguments instead.")
            return
    else:
        truths = [None] * len(paths)

    print(f"Loading CNN+LSTM model (backbone={config.cnn_lstm_backbone}, "
          f"{config.cnn_lstm_frames} frames)...\n")
    model = load_model()

    correct = 0
    graded = 0
    for path, truth in zip(paths, truths):
        r = predict(model, path)
        name = os.path.basename(path)
        verdict = r["label"]
        mark = ""
        if truth is not None:
            graded += 1
            ok = verdict == truth
            correct += ok
            mark = "  [OK]" if ok else "  [WRONG]"
        print(f"{name}")
        print(f"  true     : {truth or '—'}")
        print(f"  predicted: {verdict}{mark}")
        print(f"  REAL {r['prob_real']*100:5.1f}%   FAKE {r['prob_fake']*100:5.1f}%\n")

    if graded:
        print(f"Accuracy on graded videos: {correct}/{graded}")


if __name__ == "__main__":
    main()
