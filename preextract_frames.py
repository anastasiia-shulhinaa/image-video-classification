"""
Pre-extract video frames to JPEG files so the LSTM dataloader reads images
instead of decoding MP4 files on the fly — gives ~5-8x speedup per epoch.

Usage:
    uv run python preextract_frames.py

Output directory: datasets/FaceForensicsC23_frames/
Structure mirrors the original video folder structure:
    datasets/FaceForensicsC23_frames/
    ├── Real/
    │   ├── video_001/
    │   │   ├── frame_00.jpg ... frame_15.jpg
    ...

After running this script, set in config.py:
    use_preextracted_frames = True
    frames_dir = "datasets/FaceForensicsC23_frames"
"""

import os
import cv2
import numpy as np
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

from config import config

INPUT_DIR = config.video_dataset_dir
OUTPUT_DIR = config.video_dataset_dir + "_frames"
FRAMES = config.frames_per_video
WORKERS = 6  # parallel video decoding threads


def extract_video(args):
    video_path, out_dir = args
    if os.path.isdir(out_dir) and len(os.listdir(out_dir)) == FRAMES:
        return "skip"

    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return "empty"

    os.makedirs(out_dir, exist_ok=True)
    indices = np.linspace(0, total - 1, FRAMES, dtype=int)

    for i, fi in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ret, frame = cap.read()
        if ret:
            h = config.video_image_size
            frame = cv2.resize(frame, (h, h))
            cv2.imwrite(os.path.join(out_dir, f"frame_{i:02d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])

    cap.release()
    return "ok"


def main():
    if not os.path.isdir(INPUT_DIR):
        print(f"Input directory not found: {INPUT_DIR}")
        print("Run: uv run setup-ds --videos")
        return

    tasks = []
    for folder in sorted(os.listdir(INPUT_DIR)):
        folder_path = os.path.join(INPUT_DIR, folder)
        if not os.path.isdir(folder_path):
            continue
        for fname in sorted(os.listdir(folder_path)):
            if not fname.lower().endswith((".mp4", ".avi", ".mov")):
                continue
            video_path = os.path.join(folder_path, fname)
            stem = os.path.splitext(fname)[0]
            out_dir = os.path.join(OUTPUT_DIR, folder, stem)
            tasks.append((video_path, out_dir))

    print(f"Found {len(tasks)} videos → extracting {FRAMES} frames each to {OUTPUT_DIR}")
    print(f"Using {WORKERS} parallel workers\n")

    counts = {"ok": 0, "skip": 0, "empty": 0}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(extract_video, t): t for t in tasks}
        for f in tqdm(as_completed(futures), total=len(tasks), desc="Extracting"):
            counts[f.result()] += 1

    print(f"\nDone. Extracted: {counts['ok']}  Skipped: {counts['skip']}  Empty: {counts['empty']}")
    print(f"\nNow set in config.py:")
    print(f"  video_dataset_dir = \"{OUTPUT_DIR}\"")
    print(f"And update data/video_dataset.py to load JPEG frames instead of MP4.")


if __name__ == "__main__":
    main()
