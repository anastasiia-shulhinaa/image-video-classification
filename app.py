"""
FastAPI web app for deepfake detection inference.

Features
--------
* Compare several models on the same image (CNN, CNN-Small, Fourier,
  Fourier+CNN, ViT, CNN+LSTM) — pick one or many.
* Persistent visual gallery: create folders, keep every uploaded image,
  re-use past uploads.
* Two ways to pick an image — from your computer, or from the gallery.

Run:
    uv run python app.py
    # or:  uv run uvicorn app:app --reload --port 8000
Then open http://localhost:8000
"""

import io
import os
import re
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from torchvision import transforms

# Make project root importable when running from any directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import config
from models import (
    CNNClassifier,
    CnnLstmClassifier,
    FourierCNNClassifier,
    FourierClassifier,
    ViTClassifier,
)

ROOT = os.path.dirname(os.path.abspath(__file__))
GALLERY_DIR = os.path.join(ROOT, "gallery")
VIDEOS_DIR = os.path.join(ROOT, "uploads_videos")
DEFAULT_FOLDER = "default"
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".mov", ".webm", ".avi"}

# The single model used for video — the only approach that handles a temporal
# sequence of frames. Videos are not offered to the still-image models.
VIDEO_MODEL = "cnn_lstm"

os.makedirs(os.path.join(GALLERY_DIR, DEFAULT_FOLDER), exist_ok=True)
os.makedirs(VIDEOS_DIR, exist_ok=True)

app = FastAPI(title="Deepfake Detector")
app.mount("/gallery", StaticFiles(directory=GALLERY_DIR), name="gallery")
app.mount("/videos", StaticFiles(directory=VIDEOS_DIR), name="videos")

_IMAGENET = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def _image_transform(size: int):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        _IMAGENET,
    ])


# ---------------------------------------------------------------------------
# Model registry — declarative description of every model the app can serve.
# Models are loaded lazily on first use and cached.
# ---------------------------------------------------------------------------

MODEL_REGISTRY: dict[str, dict] = {
    "cnn": {
        "label": "CNN",
        "desc": "EfficientNetV2-S · просторовий домен",
        "ckpt": "cnn_best.pt",
        "make": lambda: CNNClassifier(backbone=config.cnn_backbone, dropout=config.cnn_dropout),
        "size": config.image_size,
        "video": False,
    },
    "cnn_small": {
        "label": "CNN-Small",
        "desc": "EfficientNet-B3 · менша ємність",
        "ckpt": "cnn_small_best.pt",
        "make": lambda: CNNClassifier(backbone=config.cnn_small_backbone, dropout=config.cnn_dropout),
        "size": config.image_size,
        "video": False,
    },
    "fourier": {
        "label": "Fourier",
        "desc": "FFT log-спектр · частотний домен",
        "ckpt": "fourier_best.pt",
        "make": lambda: FourierClassifier(dropout=config.cnn_dropout),
        "size": config.image_size,
        "video": False,
    },
    "fourier_cnn": {
        "label": "Fourier + CNN",
        "desc": "Двогілкова модель · простір + частота",
        "ckpt": "fourier_cnn_best.pt",
        "make": lambda: FourierCNNClassifier(
            backbone=config.fourier_cnn_backbone, dropout=config.fourier_cnn_dropout
        ),
        "size": config.image_size,
        "video": False,
    },
    "vit": {
        "label": "ViT",
        "desc": "Vision Transformer S/16",
        "ckpt": "vit_best.pt",
        "make": lambda: ViTClassifier(
            backbone=config.vit_backbone, dropout=config.vit_dropout, pretrained=False
        ),
        "size": config.image_size,
        "video": False,
    },
    "cnn_lstm": {
        "label": "CNN + LSTM",
        "desc": "Відео-модель · 16 кадрів послідовності",
        "ckpt": "cnn_lstm_best.pt",
        "make": lambda: CnnLstmClassifier(
            backbone=config.cnn_lstm_backbone,
            hidden_size=config.cnn_lstm_hidden_size,
            num_layers=config.cnn_lstm_num_layers,
            dropout=config.cnn_lstm_dropout,
        ),
        "size": config.video_image_size,
        "video": True,
    },
}

_loaded: dict[str, torch.nn.Module] = {}


# Models that make sense for a single still image. The LSTM/CNN+LSTM model is a
# video model (it needs a temporal sequence of frames), so it is NOT offered here.
PHOTO_MODELS = ["cnn", "cnn_small", "fourier", "fourier_cnn", "vit"]

# Shown in the side-by-side table when "All models" is chosen — every still-image
# model (LSTM is excluded: it is a video model, not a photo model).
COMPARE_MODELS = ["cnn", "cnn_small", "fourier", "fourier_cnn", "vit"]

# Top models by test metrics (Accuracy / F1 / ROC-AUC). Offered as a separate
# "Best models" comparison so the strongest approaches can be compared on their own.
#   Fourier+CNN  0.933 / 0.962 / 0.945
#   ViT          0.880 / 0.929 / 0.936
#   CNN          0.862 / 0.918 / 0.931
BEST_MODELS = ["fourier_cnn", "vit", "cnn"]


def _ckpt_path(name: str) -> str:
    return os.path.join(config.checkpoint_dir, MODEL_REGISTRY[name]["ckpt"])


def available_models() -> list[str]:
    """Photo models whose checkpoint file is present on disk."""
    return [n for n in PHOTO_MODELS if os.path.exists(_ckpt_path(n))]


def comparison_models() -> list[str]:
    """Available models included in the 'All models' comparison table."""
    return [n for n in COMPARE_MODELS if os.path.exists(_ckpt_path(n))]


def best_models() -> list[str]:
    """Available top models for the 'Best models' comparison table."""
    return [n for n in BEST_MODELS if os.path.exists(_ckpt_path(n))]


def get_model(name: str) -> torch.nn.Module:
    """Lazily build + load a model, caching the result."""
    if name in _loaded:
        return _loaded[name]
    meta = MODEL_REGISTRY[name]
    model = meta["make"]()
    state = torch.load(_ckpt_path(name), map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    model.eval()
    _loaded[name] = model
    return model


def run_inference(name: str, image: Image.Image) -> dict:
    meta = MODEL_REGISTRY[name]
    model = get_model(name)
    tensor = _image_transform(meta["size"])(image).unsqueeze(0)  # (1, 3, H, W)
    if meta["video"]:
        tensor = tensor.unsqueeze(1)  # (1, 1, 3, H, W) — single frame

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0]

    prob_real = float(probs[config.real_label])
    prob_fake = float(probs[config.fake_label])
    label = "FAKE" if prob_fake > prob_real else "REAL"
    return {
        "model": name,
        "label_text": meta["label"],
        "label": label,
        "confidence": round(max(prob_real, prob_fake), 4),
        "prob_real": round(prob_real, 4),
        "prob_fake": round(prob_fake, 4),
    }


def _extract_video_frames(path: str) -> torch.Tensor:
    """Uniformly sample config.cnn_lstm_frames frames → (T, 3, H, W) tensor."""
    size = config.video_image_size
    tf = _image_transform(size)
    T = config.cnn_lstm_frames

    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise ValueError("Cannot read frames from video")

    indices = np.linspace(0, total - 1, T, dtype=int)
    frames = []
    for fi in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ret, frame = cap.read()
        if not ret:
            frames.append(torch.zeros(3, size, size))
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(tf(Image.fromarray(frame)))
    cap.release()
    return torch.stack(frames)


def run_video_inference(path: str) -> dict:
    """Run the CNN+LSTM model on a whole video (16-frame sequence)."""
    meta = MODEL_REGISTRY[VIDEO_MODEL]
    model = get_model(VIDEO_MODEL)
    frames = _extract_video_frames(path)        # (T, 3, H, W)
    tensor = frames.unsqueeze(0)                # (1, T, 3, H, W)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0]

    prob_real = float(probs[config.real_label])
    prob_fake = float(probs[config.fake_label])
    label = "FAKE" if prob_fake > prob_real else "REAL"
    return {
        "model": VIDEO_MODEL,
        "label_text": meta["label"],
        "label": label,
        "confidence": round(max(prob_real, prob_fake), 4),
        "prob_real": round(prob_real, 4),
        "prob_fake": round(prob_fake, 4),
        "frames": config.cnn_lstm_frames,
    }


# ---------------------------------------------------------------------------
# Gallery helpers — safe filesystem access under GALLERY_DIR
# ---------------------------------------------------------------------------

_SAFE = re.compile(r"[^A-Za-z0-9._-]")


def _safe_name(name: str) -> str:
    """Sanitise a single path component (no separators, no traversal)."""
    name = os.path.basename(name.strip())
    name = _SAFE.sub("_", name)
    return name.strip("._") or "untitled"


def _folder_path(folder: str) -> str:
    return os.path.join(GALLERY_DIR, _safe_name(folder))


def list_gallery() -> list[dict]:
    folders = []
    for entry in sorted(os.listdir(GALLERY_DIR)):
        fdir = os.path.join(GALLERY_DIR, entry)
        if not os.path.isdir(fdir):
            continue
        files = []
        for fn in sorted(os.listdir(fdir), key=lambda f: os.path.getmtime(os.path.join(fdir, f)), reverse=True):
            if os.path.splitext(fn)[1].lower() in ALLOWED_EXT:
                files.append({"name": fn, "url": f"/gallery/{entry}/{fn}"})
        folders.append({"name": entry, "files": files})
    return folders


def video_model_available() -> bool:
    return os.path.exists(_ckpt_path(VIDEO_MODEL))


def list_videos() -> list[dict]:
    """Uploaded videos, newest first."""
    out = []
    for fn in sorted(os.listdir(VIDEOS_DIR),
                     key=lambda f: os.path.getmtime(os.path.join(VIDEOS_DIR, f)),
                     reverse=True):
        if os.path.splitext(fn)[1].lower() in VIDEO_EXT:
            out.append({"name": fn, "url": f"/videos/{fn}"})
    return out


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

@app.get("/api/models")
def api_models():
    avail = available_models()
    video_model = None
    if video_model_available():
        m = MODEL_REGISTRY[VIDEO_MODEL]
        video_model = {"id": VIDEO_MODEL, "label": m["label"], "desc": m["desc"]}
    return {
        "models": [
            {"id": n, "label": MODEL_REGISTRY[n]["label"], "desc": MODEL_REGISTRY[n]["desc"]}
            for n in avail
        ],
        "comparison": comparison_models(),
        "best": best_models(),
        "video_model": video_model,
    }


@app.get("/api/gallery")
def api_gallery():
    return {"folders": list_gallery()}


@app.get("/api/videos")
def api_videos():
    return {"videos": list_videos()}


@app.post("/api/upload_video")
async def api_upload_video(file: UploadFile = File(...)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in VIDEO_EXT:
        return JSONResponse({"error": f"Unsupported video type: {ext}"}, status_code=400)

    contents = await file.read()
    stem = _safe_name(os.path.splitext(file.filename or "video")[0])
    fname = f"{int(time.time() * 1000)}_{stem}{ext}"
    path = os.path.join(VIDEOS_DIR, fname)
    with open(path, "wb") as f:
        f.write(contents)

    # Reject files OpenCV can't decode, so prediction won't fail later.
    cap = cv2.VideoCapture(path)
    ok = cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) > 0
    cap.release()
    if not ok:
        os.remove(path)
        return JSONResponse({"error": "Cannot decode video"}, status_code=400)

    return {"ok": True, "name": fname, "url": f"/videos/{fname}"}


@app.delete("/api/videos/{filename}")
def api_delete_video(filename: str):
    path = os.path.join(VIDEOS_DIR, _safe_name(filename))
    if os.path.exists(path):
        os.remove(path)
    return {"ok": True}


class VideoPredictRequest(BaseModel):
    filename: str


@app.post("/api/predict_video")
def api_predict_video(req: VideoPredictRequest):
    if not video_model_available():
        return JSONResponse({"error": "Video model checkpoint not found"}, status_code=400)
    path = os.path.join(VIDEOS_DIR, _safe_name(req.filename))
    if not os.path.exists(path):
        return JSONResponse({"error": "Video not found"}, status_code=404)
    try:
        result = run_video_inference(path)
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    return {"result": result}


class FolderRequest(BaseModel):
    name: str


@app.post("/api/folders")
def api_create_folder(req: FolderRequest):
    name = _safe_name(req.name)
    os.makedirs(os.path.join(GALLERY_DIR, name), exist_ok=True)
    return {"ok": True, "name": name}


@app.delete("/api/folders/{folder}")
def api_delete_folder(folder: str):
    name = _safe_name(folder)
    if name == DEFAULT_FOLDER:
        return JSONResponse({"error": "Cannot delete the default folder"}, status_code=400)
    fdir = os.path.join(GALLERY_DIR, name)
    if os.path.isdir(fdir):
        for fn in os.listdir(fdir):
            os.remove(os.path.join(fdir, fn))
        os.rmdir(fdir)
    return {"ok": True}


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...), folder: str = Form(DEFAULT_FOLDER)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXT:
        return JSONResponse({"error": f"Unsupported file type: {ext}"}, status_code=400)

    contents = await file.read()
    try:
        Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        return JSONResponse({"error": "Cannot decode image"}, status_code=400)

    fdir = _folder_path(folder)
    os.makedirs(fdir, exist_ok=True)
    stem = _safe_name(os.path.splitext(file.filename or "image")[0])
    fname = f"{int(time.time() * 1000)}_{stem}{ext}"
    with open(os.path.join(fdir, fname), "wb") as f:
        f.write(contents)

    return {"ok": True, "folder": _safe_name(folder), "name": fname,
            "url": f"/gallery/{_safe_name(folder)}/{fname}"}


@app.delete("/api/files/{folder}/{filename}")
def api_delete_file(folder: str, filename: str):
    path = os.path.join(_folder_path(folder), _safe_name(filename))
    if os.path.exists(path):
        os.remove(path)
    return {"ok": True}


class PredictRequest(BaseModel):
    models: list[str]
    folder: str
    filename: str


@app.post("/api/predict")
def api_predict(req: PredictRequest):
    path = os.path.join(_folder_path(req.folder), _safe_name(req.filename))
    if not os.path.exists(path):
        return JSONResponse({"error": "Image not found"}, status_code=404)
    try:
        image = Image.open(path).convert("RGB")
    except Exception:
        return JSONResponse({"error": "Cannot decode image"}, status_code=400)

    avail = set(available_models())
    chosen = [m for m in req.models if m in avail]
    if not chosen:
        return JSONResponse({"error": "No valid models selected"}, status_code=400)

    results = []
    for name in chosen:
        try:
            results.append(run_inference(name, image))
        except Exception as e:  # one model failing shouldn't kill the rest
            results.append({"model": name, "label_text": MODEL_REGISTRY[name]["label"],
                            "error": str(e)})
    return {"results": results}


# ---------------------------------------------------------------------------
# Frontend (single-page app)
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="uk">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Deepfake Detector</title>
<style>
  :root{
    --bg:#0d0e12; --panel:#16181f; --raise:#21242e; --ink:#e7e8ee; --muted:#878b9b;
    --line:#262934; --accent:#6d6dfb; --accent-soft:rgba(109,109,251,.16);
    --real:#34d399; --real-soft:rgba(52,211,153,.14); --fake:#fb7185; --fake-soft:rgba(251,113,133,.14);
    --shadow:0 1px 2px rgba(0,0,0,.3),0 12px 32px rgba(0,0,0,.4);
    --radius:14px;
  }
  *{box-sizing:border-box;margin:0;padding:0}
  body{font-family:'Inter',system-ui,-apple-system,'Segoe UI',sans-serif;
       background:var(--bg);color:var(--ink);line-height:1.5;-webkit-font-smoothing:antialiased}
  .app{display:grid;grid-template-columns:300px 1fr;min-height:100vh;transition:grid-template-columns .26s ease}

  /* ---------- Collapsible sidebar ---------- */
  .app.nav-collapsed{grid-template-columns:0 1fr}
  .app.nav-collapsed .sidebar{transform:translateX(-100%)}
  .collapse-btn{margin-left:auto;border:none;background:var(--bg);color:var(--muted);
        width:26px;height:26px;border-radius:7px;cursor:pointer;font-size:17px;line-height:1;
        display:grid;place-items:center;transition:.15s;flex-shrink:0}
  .collapse-btn:hover{background:var(--raise);color:var(--ink)}
  .reopen{position:fixed;top:16px;left:16px;z-index:40;display:none;
        width:42px;height:42px;border-radius:11px;border:1px solid var(--line);
        background:var(--panel);color:var(--ink);font-size:18px;cursor:pointer;
        box-shadow:var(--shadow);place-items:center;transition:.15s}
  .reopen:hover{border-color:var(--accent);color:var(--accent)}
  .app.nav-collapsed .reopen{display:grid}

  /* ---------- Sidebar / gallery ---------- */
  .sidebar{background:var(--panel);border-right:1px solid var(--line);
           display:flex;flex-direction:column;height:100vh;position:sticky;top:0;
           overflow:hidden;transition:transform .26s ease}
  .brand{padding:22px 22px 16px;display:flex;align-items:center;gap:10px;
         border-bottom:1px solid var(--line)}
  .brand .dot{width:26px;height:26px;border-radius:8px;
        background:linear-gradient(135deg,var(--accent),#9b5bf0);
        display:grid;place-items:center;color:#fff;font-size:14px}
  .brand b{font-size:.95rem;font-weight:650}
  .brand span{font-size:.7rem;color:var(--muted);display:block;font-weight:500}

  .gal-head{padding:16px 18px 8px;display:flex;align-items:center;justify-content:space-between}
  .gal-head h2{font-size:.74rem;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);font-weight:600}
  .icon-btn{border:none;background:var(--accent-soft);color:var(--accent);
        width:24px;height:24px;border-radius:7px;cursor:pointer;font-size:15px;
        display:grid;place-items:center;transition:.15s}
  .icon-btn:hover{background:var(--accent);color:#fff}

  .folders{padding:0 12px;display:flex;flex-direction:column;gap:2px}
  .folder{display:flex;align-items:center;gap:8px;padding:8px 10px;border-radius:9px;
          cursor:pointer;font-size:.85rem;color:#444;transition:.12s;position:relative}
  .folder:hover{background:var(--bg)}
  .folder.active{background:var(--accent-soft);color:var(--accent);font-weight:600}
  .folder .count{margin-left:auto;font-size:.7rem;color:var(--muted);
        background:var(--bg);padding:1px 7px;border-radius:20px}
  .folder.active .count{background:#fff}
  .folder .del{opacity:0;margin-left:6px;color:var(--muted);font-size:14px}
  .folder:hover .del{opacity:1}
  .folder .del:hover{color:var(--fake)}

  .thumbs{padding:12px;overflow-y:auto;flex:1;
          display:grid;grid-template-columns:1fr 1fr;gap:8px;align-content:start}
  .thumb{position:relative;aspect-ratio:1;border-radius:10px;overflow:hidden;
         cursor:pointer;border:2px solid transparent;background:var(--bg)}
  .thumb img{width:100%;height:100%;object-fit:cover;display:block}
  .thumb.sel{border-color:var(--accent);box-shadow:0 0 0 3px var(--accent-soft)}
  .thumb .x{position:absolute;top:4px;right:4px;width:20px;height:20px;border-radius:6px;
        background:rgba(0,0,0,.55);color:#fff;border:none;cursor:pointer;font-size:12px;
        display:none;place-items:center}
  .thumb:hover .x{display:grid}
  .thumb:hover{border-color:var(--accent)}
  .empty{grid-column:1/-1;text-align:center;color:var(--muted);font-size:.78rem;padding:24px 8px}

  /* Floating full-image preview shown when hovering a thumbnail */
  .hover-zoom{position:fixed;z-index:60;display:none;pointer-events:none;width:320px;
        background:var(--panel);border:1px solid var(--line);border-radius:12px;
        box-shadow:var(--shadow);padding:8px;animation:rise .12s ease}
  .hover-zoom img{width:100%;max-height:300px;object-fit:contain;border-radius:8px;display:block;background:var(--bg)}

  /* ---------- Main ---------- */
  .main{padding:34px 40px 60px;max-width:920px;width:100%;margin:0 auto}
  .title{margin-bottom:6px;font-size:1.5rem;font-weight:700;letter-spacing:-.02em}
  .subtitle{color:var(--muted);font-size:.9rem;margin-bottom:26px}

  .panel{background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);
         box-shadow:var(--shadow);padding:22px;margin-bottom:20px}
  .panel h3{font-size:.95rem;font-weight:650;margin-bottom:14px;display:flex;align-items:center;gap:8px}
  .panel h3 .n{width:20px;height:20px;border-radius:6px;background:var(--accent-soft);
        color:var(--accent);font-size:.72rem;display:grid;place-items:center;font-weight:700}

  .seg{display:inline-flex;background:var(--bg);border-radius:10px;padding:4px;gap:4px;margin-bottom:18px}
  .seg button{border:none;background:none;padding:7px 16px;border-radius:7px;cursor:pointer;
        font-size:.83rem;color:var(--muted);font-weight:550;transition:.15s}
  .seg button.active{background:var(--raise);color:var(--ink);box-shadow:var(--shadow)}

  .dropzone{border:1.5px dashed var(--line);border-radius:12px;padding:34px;text-align:center;
        cursor:pointer;transition:.15s;color:var(--muted)}
  .dropzone:hover,.dropzone.drag{border-color:var(--accent);background:var(--accent-soft);color:var(--accent)}
  .dropzone .big{font-size:26px;margin-bottom:8px}
  .dropzone b{color:var(--accent)}
  .hint{font-size:.8rem;color:var(--muted);text-align:center;padding:14px}

  .preview-wrap{display:none;align-items:center;gap:16px;margin-top:16px;
        background:var(--bg);border-radius:12px;padding:12px}
  .preview-wrap img{width:84px;height:84px;border-radius:10px;object-fit:cover}
  .preview-wrap video{width:280px;height:168px;border-radius:10px;object-fit:contain;background:#000;cursor:pointer}
  .preview-wrap .meta b{font-size:.88rem;word-break:break-all}
  .preview-wrap .meta span{font-size:.76rem;color:var(--muted);display:block;margin-top:2px}
  .vfull{margin-top:10px;border:1px solid var(--line);background:var(--raise);color:var(--ink);
        padding:7px 12px;border-radius:9px;cursor:pointer;font-size:.8rem;font-weight:550;transition:.15s}
  .vfull:hover{border-color:var(--accent);color:var(--accent)}

  /* uploaded-video list */
  .vlist{margin-top:12px;display:flex;flex-direction:column;gap:6px}
  .vrow{display:flex;align-items:center;gap:10px;padding:10px 12px;border-radius:10px;
        background:var(--bg);border:1.5px solid var(--line);cursor:pointer;transition:.12s}
  .vrow:hover{border-color:var(--accent)}
  .vrow.sel{border-color:var(--accent);box-shadow:0 0 0 3px var(--accent-soft)}
  .vrow .ico{font-size:1.1rem}
  .vrow .vname{flex:1;font-size:.84rem;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .vrow .x{border:none;background:none;color:var(--muted);cursor:pointer;font-size:14px}
  .vrow .x:hover{color:var(--fake)}

  /* model multi-select dropdown */
  .dropdown{position:relative}
  .dd-field{width:100%;display:flex;align-items:center;justify-content:space-between;gap:12px;
        background:var(--bg);border:1.5px solid var(--line);border-radius:11px;
        padding:12px 14px;cursor:pointer;color:var(--ink);font-size:.88rem;font-weight:550;text-align:left}
  .dd-field:hover{border-color:var(--accent)}
  .dd-field #ddLabel{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .dd-caret{color:var(--muted);transition:.2s;flex-shrink:0}
  .dropdown.open .dd-caret{transform:rotate(180deg)}
  .dd-menu{position:absolute;top:calc(100% + 6px);left:0;right:0;z-index:30;
        background:var(--panel);border:1px solid var(--line);border-radius:12px;
        box-shadow:var(--shadow);padding:6px;display:none;max-height:340px;overflow:auto}
  .dropdown.open .dd-menu{display:block}
  .dd-item{display:flex;align-items:center;gap:10px;padding:10px 12px;border-radius:9px;
        cursor:pointer;transition:.12s}
  .dd-item:hover{background:var(--bg)}
  .dd-item .tick{width:18px;height:18px;border-radius:6px;border:1.5px solid var(--line);
        display:grid;place-items:center;font-size:11px;color:transparent;flex-shrink:0}
  .dd-item.on .tick{background:var(--accent);border-color:var(--accent);color:#fff}
  .dd-item .txt{display:flex;flex-direction:column}
  .dd-item b{font-size:.86rem;font-weight:600}
  .dd-item .desc{font-size:.74rem;color:var(--muted);margin-top:2px}
  .dd-all{border-bottom:1px solid var(--line);border-radius:0;margin:0 0 4px}

  .run{width:100%;border:none;border-radius:12px;padding:15px;font-size:.95rem;font-weight:650;
        cursor:pointer;color:#fff;background:var(--accent);transition:.15s;box-shadow:var(--shadow)}
  .run:hover{filter:brightness(1.06)}
  .run:disabled{background:#c7c9d6;cursor:not-allowed;box-shadow:none}

  .results{margin-top:24px;display:grid;gap:12px}
  .res{background:var(--panel);border:1px solid var(--line);border-radius:12px;
        box-shadow:var(--shadow);padding:16px 18px;display:flex;align-items:center;gap:16px;
        animation:rise .25s ease}
  @keyframes rise{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
  .res .name{width:120px;flex-shrink:0}
  .res .name b{font-size:.9rem}
  .res .name span{font-size:.72rem;color:var(--muted);display:block}
  .verdict{font-size:.78rem;font-weight:700;padding:5px 12px;border-radius:8px;letter-spacing:.03em}
  .verdict.REAL{background:var(--real-soft);color:var(--real)}
  .verdict.FAKE{background:var(--fake-soft);color:var(--fake)}
  .res .bars{flex:1;display:flex;flex-direction:column;gap:6px;min-width:120px}
  .barline{display:flex;align-items:center;gap:8px;font-size:.72rem;color:var(--muted)}
  .barline .track{flex:1;height:6px;background:var(--bg);border-radius:4px;overflow:hidden}
  .barline .fill{height:100%;border-radius:4px;transition:width .5s ease}
  .barline .pct{width:42px;text-align:right;font-variant-numeric:tabular-nums;color:var(--ink)}
  .res .err{color:var(--fake);font-size:.8rem}

  /* ---------- Comparison table (All models) ---------- */
  .cmp{margin-top:24px;background:var(--panel);border:1px solid var(--line);border-radius:12px;
        box-shadow:var(--shadow);overflow:hidden;animation:rise .25s ease}
  .cmp .cap{padding:15px 18px;font-size:.92rem;font-weight:650;border-bottom:1px solid var(--line);
        display:flex;align-items:center;gap:8px}
  .cmp .cap .tag{font-size:.7rem;font-weight:600;color:var(--accent);background:var(--accent-soft);
        padding:3px 9px;border-radius:6px;margin-left:auto}
  .cmp table{width:100%;border-collapse:collapse}
  .cmp th,.cmp td{padding:13px 18px;text-align:left;border-bottom:1px solid var(--line)}
  .cmp th{color:var(--muted);font-weight:600;font-size:.7rem;text-transform:uppercase;letter-spacing:.05em}
  .cmp tbody tr:last-child td{border-bottom:none}
  .cmp tbody tr:hover{background:var(--bg)}
  .cmp td .mname{font-size:.86rem;font-weight:600}
  .cmp td .mdesc{font-size:.72rem;color:var(--muted)}
  .cmp td.num{font-variant-numeric:tabular-nums;font-size:.85rem;white-space:nowrap}
  .cmp .pill{display:inline-block;font-size:.72rem;font-weight:700;padding:4px 11px;border-radius:7px;letter-spacing:.03em}
  .cmp .pill.REAL{background:var(--real-soft);color:var(--real)}
  .cmp .pill.FAKE{background:var(--fake-soft);color:var(--fake)}
  .cmp .mini{display:inline-block;width:54px;height:5px;border-radius:3px;background:var(--bg);
        overflow:hidden;vertical-align:middle;margin-right:8px}
  .cmp .mini i{display:block;height:100%}

  .toast{position:fixed;bottom:24px;left:50%;transform:translateX(-50%) translateY(20px);
        background:var(--raise);color:var(--ink);border:1px solid var(--line);
        padding:11px 20px;border-radius:10px;font-size:.84rem;
        opacity:0;transition:.25s;pointer-events:none;z-index:50}
  .toast.show{opacity:1;transform:translateX(-50%) translateY(0)}
  .spin{display:inline-block;width:15px;height:15px;border:2px solid rgba(255,255,255,.4);
        border-top-color:#fff;border-radius:50%;animation:sp .7s linear infinite;vertical-align:-2px}
  @keyframes sp{to{transform:rotate(360deg)}}
  @media(max-width:760px){.app{grid-template-columns:1fr}.sidebar{height:auto;position:static}}
</style>
</head>
<body>
<div class="app">
  <button class="reopen" id="reopenBtn" title="Показати галерею">☰</button>
  <!-- Sidebar -->
  <aside class="sidebar">
    <div class="brand">
      <div class="dot">◆</div>
      <div><b>Deepfake Detector</b><span>порівняння моделей</span></div>
      <button class="collapse-btn" id="collapseBtn" title="Згорнути галерею">‹</button>
    </div>
    <div class="gal-head">
      <h2>Папки</h2>
      <button class="icon-btn" id="newFolder" title="Нова папка">+</button>
    </div>
    <div class="folders" id="folders"></div>
    <div class="gal-head"><h2>Зображення</h2></div>
    <div class="thumbs" id="thumbs"></div>
  </aside>

  <!-- Main -->
  <main class="main">
    <div class="title">Виявлення фейкових зображень</div>
    <div class="subtitle">Оберіть зображення та моделі — і порівняйте їхні прогнози.</div>

    <!-- Models -->
    <section class="panel">
      <h3><span class="n">1</span> Модель</h3>
      <div class="dropdown" id="modelDropdown">
        <button class="dd-field" id="ddField" type="button">
          <span id="ddLabel">Завантаження…</span>
          <span class="dd-caret">▾</span>
        </button>
        <div class="dd-menu" id="ddMenu">
          <div class="dd-item dd-all on" data-id="__all">
            <span class="tick">✓</span>
            <div class="txt"><b>Усі моделі</b><span class="desc">порівняння всіх підходів</span></div>
          </div>
          <div class="dd-item dd-all" data-id="__best">
            <span class="tick">✓</span>
            <div class="txt"><b>Найкращі моделі</b><span class="desc">топ-3: Fourier+CNN · ViT · CNN</span></div>
          </div>
        </div>
      </div>
    </section>

    <!-- Source -->
    <section class="panel">
      <h3><span class="n">2</span> Джерело зображення</h3>
      <div class="seg" id="seg">
        <button data-src="computer" class="active">💻 З комп'ютера</button>
        <button data-src="gallery">🖼 З галереї</button>
        <button data-src="video">🎬 Відео</button>
      </div>
      <div id="srcComputer">
        <input type="file" id="fileInput" accept="image/*" hidden>
        <div class="dropzone" id="dropzone">
          <div class="big">⬆</div>
          <div>Перетягніть або <b>натисніть, щоб вибрати</b></div>
          <div style="font-size:.76rem;margin-top:4px">JPG · PNG · WEBP</div>
        </div>
      </div>
      <div id="srcGallery" style="display:none">
        <div class="hint">Оберіть зображення з галереї зліва ←</div>
      </div>
      <div id="srcVideo" style="display:none">
        <input type="file" id="videoInput" accept="video/*" hidden>
        <div class="dropzone" id="videoDrop">
          <div class="big">🎬</div>
          <div>Перетягніть відео або <b>натисніть, щоб вибрати</b></div>
          <div style="font-size:.76rem;margin-top:4px">MP4 · MOV · WEBM</div>
        </div>
        <div class="vlist" id="videoList"></div>
      </div>
      <div class="preview-wrap" id="preview">
        <img id="previewImg">
        <div class="meta"><b id="previewName">—</b><span id="previewFolder"></span></div>
      </div>
      <div class="preview-wrap" id="videoPreviewWrap">
        <video id="videoPreview" controls playsinline></video>
        <div class="meta">
          <b id="videoPreviewName">—</b>
          <span>🎬 відео · 16 кадрів для аналізу</span>
          <button class="vfull" id="videoFull" type="button">⛶ На весь екран</button>
        </div>
      </div>
    </section>

    <button class="run" id="run" disabled>Аналізувати</button>
    <div class="results" id="results"></div>
  </main>
</div>
<div class="toast" id="toast"></div>
<div class="hover-zoom" id="hoverZoom"><img alt=""></div>

<script>
const state = { folder: 'default', selected: null, models: [], comparison: [], best: [], choice: '__all',
                source: 'computer', video: null, videoModel: null };
const $ = id => document.getElementById(id);
const toast = msg => { const t=$('toast'); t.textContent=msg; t.classList.add('show'); setTimeout(()=>t.classList.remove('show'),2200); };

async function api(url, opts){ const r = await fetch(url, opts); return r.json(); }

// ---------- Models (single choice: one model OR all) ----------
async function loadModels(){
  const d = await api('/api/models');
  state.models = d.models;
  state.comparison = d.comparison || [];
  state.best = d.best || [];
  state.videoModel = d.video_model || null;
  // Disable the 🎬 Відео tab if the video checkpoint is missing.
  const vbtn = $('seg').querySelector('[data-src="video"]');
  if(!state.videoModel){ vbtn.disabled=true; vbtn.title='Чекпойнт відео-моделі не знайдено'; vbtn.style.opacity=.4; }
  if(!state.models.length){ $('ddLabel').textContent='Чекпойнтів не знайдено'; $('ddField').disabled=true; return; }
  const menu=$('ddMenu');
  state.models.forEach(m=>{
    const el=document.createElement('div');
    el.className='dd-item'; el.dataset.id=m.id;
    el.innerHTML=`<span class="tick">✓</span><div class="txt"><b>${m.label}</b><span class="desc">${m.desc}</span></div>`;
    el.onclick=e=>{ e.stopPropagation(); pickModel(m.id); };
    menu.appendChild(el);
  });
  pickModel('__all');
}
function pickModel(id){
  state.choice=id;
  $('ddMenu').querySelectorAll('.dd-item').forEach(el=>el.classList.toggle('on', el.dataset.id===id));
  const m=state.models.find(x=>x.id===id);
  $('ddLabel').textContent = id==='__all' ? `Усі моделі (порівняння)`
                           : id==='__best' ? `Найкращі моделі (топ-3)`
                           : (m?m.label:id);
  $('modelDropdown').classList.remove('open');
  syncRun();
}
$('ddMenu').querySelectorAll('.dd-all').forEach(el=>el.onclick=e=>{ e.stopPropagation(); pickModel(el.dataset.id); });
$('ddField').onclick=e=>{ e.stopPropagation(); $('modelDropdown').classList.toggle('open'); };
$('ddMenu').onclick=e=>e.stopPropagation();
document.addEventListener('click',()=>$('modelDropdown').classList.remove('open'));

// ---------- Collapsible gallery sidebar ----------
$('collapseBtn').onclick=()=>document.querySelector('.app').classList.add('nav-collapsed');
$('reopenBtn').onclick=()=>document.querySelector('.app').classList.remove('nav-collapsed');

// ---------- Gallery ----------
async function loadGallery(){
  const d = await api('/api/gallery');
  const folders = d.folders;
  if(!folders.find(f=>f.name===state.folder)) state.folder = folders[0]?.name || 'default';
  $('folders').innerHTML = folders.map(f=>`
    <div class="folder ${f.name===state.folder?'active':''}" data-f="${f.name}">
      📁 <span>${f.name}</span><span class="count">${f.files.length}</span>
      ${f.name!=='default'?'<span class="del" title="Видалити">🗑</span>':''}
    </div>`).join('');
  $('folders').querySelectorAll('.folder').forEach(el=>{
    el.querySelector('span').onclick=()=>{ state.folder=el.dataset.f; loadGallery(); };
    el.onclick=e=>{ if(e.target.classList.contains('del'))return; state.folder=el.dataset.f; loadGallery(); };
    const del=el.querySelector('.del');
    if(del) del.onclick=async e=>{ e.stopPropagation();
      if(!confirm(`Видалити папку "${el.dataset.f}" з усіма зображеннями?`))return;
      await api('/api/folders/'+el.dataset.f,{method:'DELETE'});
      if(state.folder===el.dataset.f) state.folder='default';
      loadGallery();
    };
  });
  const cur = folders.find(f=>f.name===state.folder);
  const files = cur?cur.files:[];
  $('thumbs').innerHTML = files.length ? files.map(f=>`
    <div class="thumb ${state.selected&&state.selected.url===f.url?'sel':''}" data-name="${f.name}" data-url="${f.url}">
      <img src="${f.url}"><button class="x" title="Видалити">✕</button>
    </div>`).join('') : '<div class="empty">Порожньо.<br>Завантажте зображення.</div>';
  $('thumbs').querySelectorAll('.thumb').forEach(t=>{
    t.onclick=e=>{ if(e.target.classList.contains('x'))return;
      selectImage({folder:state.folder, name:t.dataset.name, url:t.dataset.url}); };
    t.querySelector('.x').onclick=async e=>{ e.stopPropagation();
      hideZoom();
      await api(`/api/files/${state.folder}/${t.dataset.name}`,{method:'DELETE'});
      if(state.selected&&state.selected.name===t.dataset.name) clearSelection();
      loadGallery();
    };
    // Hover: show the full image, slightly enlarged, beside the gallery.
    t.addEventListener('mouseenter',()=>showZoom(t.dataset.url, t));
    t.addEventListener('mouseleave',hideZoom);
  });
}

// ---------- Thumbnail hover-zoom ----------
const _hz=$('hoverZoom'), _hzImg=_hz.querySelector('img');
function showZoom(url, anchor){
  _hzImg.src=url;
  _hz.style.display='block';
  const r=anchor.getBoundingClientRect();
  // Place just to the right of the sidebar, vertically near the thumb (clamped).
  const left=Math.max(r.right+14, 312);
  let top=r.top + r.height/2 - 150;
  top=Math.max(12, Math.min(top, window.innerHeight-316));
  _hz.style.left=left+'px';
  _hz.style.top=top+'px';
}
function hideZoom(){ _hz.style.display='none'; _hzImg.removeAttribute('src'); }

$('newFolder').onclick=async()=>{
  const name=prompt('Назва нової папки:'); if(!name)return;
  const d=await api('/api/folders',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name})});
  state.folder=d.name; loadGallery(); toast('Папку створено');
};

// ---------- Selection ----------
function selectImage(img){
  state.selected=img;
  $('preview').style.display='flex';
  $('previewImg').src=img.url;
  $('previewName').textContent=img.name.replace(/^\d+_/,'');
  $('previewFolder').textContent='📁 '+img.folder;
  $('thumbs').querySelectorAll('.thumb').forEach(t=>t.classList.toggle('sel',t.dataset.url===img.url));
  syncRun();
}
function clearSelection(){ state.selected=null; $('preview').style.display='none'; syncRun(); }
function syncRun(){
  const ready = state.source==='video' ? !!state.video : !!(state.selected && state.choice);
  $('run').disabled = !ready;
}

// ---------- Source toggle ----------
$('seg').querySelectorAll('button').forEach(b=>b.onclick=()=>{
  if(b.disabled) return;
  $('seg').querySelectorAll('button').forEach(x=>x.classList.remove('active'));
  b.classList.add('active'); state.source=b.dataset.src;
  const isVideo = state.source==='video';
  $('srcComputer').style.display = state.source==='computer'?'block':'none';
  $('srcGallery').style.display  = state.source==='gallery'?'block':'none';
  $('srcVideo').style.display    = isVideo?'block':'none';
  // Image preview only for image sources; video preview only for video source.
  $('preview').style.display = (!isVideo && state.selected)?'flex':'none';
  $('videoPreviewWrap').style.display = (isVideo && state.video)?'flex':'none';
  lockModelForVideo(isVideo);
  if(isVideo) loadVideos();
  syncRun();
});

// In video mode only the CNN+LSTM model applies — lock the model dropdown.
function lockModelForVideo(on){
  const dd=$('modelDropdown'), field=$('ddField');
  if(on){
    dd.classList.remove('open');
    field.disabled=true; field.style.opacity=.7; field.style.cursor='default';
    $('ddLabel').textContent = state.videoModel ? state.videoModel.label+' · відео-модель' : 'CNN + LSTM';
  } else {
    field.disabled=false; field.style.opacity=1; field.style.cursor='pointer';
    pickModel(state.choice);   // restore previous image-model label
  }
}

// ---------- Video upload / select ----------
async function loadVideos(){
  const d = await api('/api/videos');
  const vids = d.videos || [];
  $('videoList').innerHTML = vids.length ? vids.map(v=>`
    <div class="vrow ${state.video&&state.video.name===v.name?'sel':''}" data-name="${v.name}" data-url="${v.url}">
      <span class="ico">🎬</span><span class="vname">${v.name.replace(/^\d+_/,'')}</span>
      <button class="x" title="Видалити">✕</button>
    </div>`).join('') : '<div class="hint">Ще немає завантажених відео.</div>';
  $('videoList').querySelectorAll('.vrow').forEach(row=>{
    row.onclick=e=>{ if(e.target.classList.contains('x'))return;
      selectVideo({name:row.dataset.name, url:row.dataset.url}); };
    row.querySelector('.x').onclick=async e=>{ e.stopPropagation();
      await api('/api/videos/'+row.dataset.name,{method:'DELETE'});
      if(state.video&&state.video.name===row.dataset.name){ state.video=null; $('videoPreviewWrap').style.display='none'; syncRun(); }
      loadVideos();
    };
  });
}
function selectVideo(v){
  state.video=v;
  $('videoPreviewWrap').style.display='flex';
  $('videoPreview').src=v.url;
  $('videoPreviewName').textContent=v.name.replace(/^\d+_/,'');
  $('videoList').querySelectorAll('.vrow').forEach(r=>r.classList.toggle('sel',r.dataset.name===v.name));
  syncRun();
}
// Watch the selected video full-screen (button or click on the player).
function goFullscreen(){
  const v=$('videoPreview');
  const req=v.requestFullscreen||v.webkitRequestFullscreen||v.webkitEnterFullscreen;
  if(req){ req.call(v); v.play().catch(()=>{}); }
}
$('videoFull').onclick=goFullscreen;
$('videoPreview').addEventListener('dblclick',goFullscreen);
const vdz=$('videoDrop'), vfi=$('videoInput');
vdz.onclick=()=>vfi.click();
vfi.onchange=()=>{ if(vfi.files[0]) uploadVideo(vfi.files[0]); };
['dragover','dragenter'].forEach(ev=>vdz.addEventListener(ev,e=>{e.preventDefault();vdz.classList.add('drag');}));
['dragleave','drop'].forEach(ev=>vdz.addEventListener(ev,e=>{e.preventDefault();vdz.classList.remove('drag');}));
vdz.addEventListener('drop',e=>{ const f=e.dataTransfer.files[0]; if(f)uploadVideo(f); });
async function uploadVideo(file){
  const fd=new FormData(); fd.append('file',file);
  vdz.querySelector('.big').textContent='⏳';
  const d=await api('/api/upload_video',{method:'POST',body:fd});
  vdz.querySelector('.big').textContent='🎬';
  if(d.error){ toast(d.error); return; }
  await loadVideos();
  selectVideo({name:d.name,url:d.url});
  toast('Відео завантажено');
}

// ---------- Upload ----------
const dz=$('dropzone'), fi=$('fileInput');
dz.onclick=()=>fi.click();
fi.onchange=()=>{ if(fi.files[0]) upload(fi.files[0]); };
['dragover','dragenter'].forEach(ev=>dz.addEventListener(ev,e=>{e.preventDefault();dz.classList.add('drag');}));
['dragleave','drop'].forEach(ev=>dz.addEventListener(ev,e=>{e.preventDefault();dz.classList.remove('drag');}));
dz.addEventListener('drop',e=>{ const f=e.dataTransfer.files[0]; if(f)upload(f); });

async function upload(file){
  const fd=new FormData(); fd.append('file',file); fd.append('folder',state.folder);
  dz.querySelector('.big').textContent='⏳';
  const d=await api('/api/upload',{method:'POST',body:fd});
  dz.querySelector('.big').textContent='⬆';
  if(d.error){ toast(d.error); return; }
  await loadGallery();
  selectImage({folder:d.folder,name:d.name,url:d.url});
  toast('Завантажено до «'+d.folder+'»');
}

// ---------- Predict ----------
$('run').onclick=async()=>{
  if(state.source==='video'){ predictVideo(); return; }
  if(!state.selected||!state.choice)return;
  const isCompare = state.choice==='__all' || state.choice==='__best';
  const models = state.choice==='__all'  ? state.comparison
               : state.choice==='__best' ? state.best
               : [state.choice];
  if(!models.length){ toast('Немає доступних моделей'); return; }
  const btn=$('run'); btn.disabled=true; btn.innerHTML='<span class="spin"></span> Аналіз...';
  $('results').innerHTML='';
  const d=await api('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({models,folder:state.selected.folder,filename:state.selected.name})});
  btn.innerHTML='Аналізувати'; syncRun();
  if(d.error){ toast(d.error); return; }
  isCompare ? renderTable(d.results, state.choice) : renderResults(d.results);
};

async function predictVideo(){
  if(!state.video) return;
  const btn=$('run'); btn.disabled=true; btn.innerHTML='<span class="spin"></span> Аналіз відео...';
  $('results').innerHTML='';
  const d=await api('/api/predict_video',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({filename:state.video.name})});
  btn.innerHTML='Аналізувати'; syncRun();
  if(d.error){ toast(d.error); return; }
  renderResults([d.result]);
}

function renderResults(results){
  $('results').innerHTML = results.map(r=>{
    if(r.error) return `<div class="res"><div class="name"><b>${r.label_text}</b></div><div class="err">⚠ ${r.error}</div></div>`;
    const real=(r.prob_real*100), fake=(r.prob_fake*100);
    return `<div class="res">
      <div class="name"><b>${r.label_text}</b><span>${(r.confidence*100).toFixed(1)}% впевн.</span></div>
      <div class="verdict ${r.label}">${r.label}</div>
      <div class="bars">
        <div class="barline"><span style="width:34px">REAL</span><div class="track"><div class="fill" style="width:${real}%;background:var(--real)"></div></div><span class="pct">${real.toFixed(1)}%</span></div>
        <div class="barline"><span style="width:34px">FAKE</span><div class="track"><div class="fill" style="width:${fake}%;background:var(--fake)"></div></div><span class="pct">${fake.toFixed(1)}%</span></div>
      </div>
    </div>`;
  }).join('');
  $('results').scrollIntoView({behavior:'smooth',block:'nearest'});
}

function renderTable(results, choice){
  const ok = results.filter(r=>!r.error);
  const fakeVotes = ok.filter(r=>r.label==='FAKE').length;
  const consensus = ok.length ? (fakeVotes > ok.length/2 ? 'FAKE' : fakeVotes===ok.length/2 ? 'НІЧИЯ' : 'REAL') : '—';
  const caption = choice==='__best' ? 'Порівняння найкращих моделей' : 'Порівняння моделей';
  const rows = results.map(r=>{
    if(r.error) return `<tr><td><div class="mname">${r.label_text}</div></td>
        <td colspan="3" class="err">⚠ ${r.error}</td></tr>`;
    const real=(r.prob_real*100), fake=(r.prob_fake*100);
    return `<tr>
      <td><div class="mname">${r.label_text}</div></td>
      <td><span class="pill ${r.label}">${r.label}</span></td>
      <td class="num"><span class="mini"><i style="width:${real}%;background:var(--real)"></i></span>${real.toFixed(1)}%</td>
      <td class="num"><span class="mini"><i style="width:${fake}%;background:var(--fake)"></i></span>${fake.toFixed(1)}%</td>
      <td class="num">${(r.confidence*100).toFixed(1)}%</td>
    </tr>`;
  }).join('');
  $('results').innerHTML = `<div class="cmp">
    <div class="cap">${caption}
      <span class="tag">Консенсус: ${consensus} · ${fakeVotes}/${ok.length} FAKE</span>
    </div>
    <table>
      <thead><tr><th>Модель</th><th>Вердикт</th><th>REAL</th><th>FAKE</th><th>Впевненість</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
  </div>`;
  $('results').scrollIntoView({behavior:'smooth',block:'nearest'});
}

// ---------- Init ----------
loadModels(); loadGallery();
</script>
</body>
</html>"""


def serve():
    import threading
    import webbrowser

    import uvicorn

    url = "http://127.0.0.1:8000"
    # Open the browser shortly after the server starts (runs once, in this process).
    threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"\n  Deepfake Detector -> {url}\n")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)


if __name__ == "__main__":
    serve()
