"""
Dataset setup utility.

Usage:
    # Verify image dataset labels (run before training):
    python download_datasets.py --check-labels

    # Download video dataset to datasets/FaceForensicsC23:
    python download_datasets.py --videos

    # Do both:
    python download_datasets.py --check-labels --videos
"""

import argparse
import os


def check_image_labels():
    """Load a few samples from the HF image dataset and show the label mapping."""
    print("Loading image dataset from HuggingFace...")
    from datasets import load_dataset
    ds = load_dataset("RohanRamesh/faceforensics-images", split="train")

    if "label" not in ds.features:
        print("ERROR: 'label' column not found in dataset.")
        print("Features available:", list(ds.features.keys()))
        print(
            "\nThe dataset may store all images in a single flat directory.\n"
            "In that case, manual labelling is required (see README)."
        )
        return

    label_feature = ds.features["label"]
    print("\nLabel feature info:", label_feature)
    if hasattr(label_feature, "names"):
        print("Class names (index → name):")
        for i, name in enumerate(label_feature.names):
            print(f"  {i} → '{name}'")
        print(
            "\nCheck config.py → hf_real_class_idx and set it to the index "
            "that corresponds to your 'real' class name."
        )
    else:
        print("No class names found. Unique label values in first 200 rows:")
        sample = ds.select(range(min(200, len(ds))))
        print(set(sample["label"]))

    print(f"\nTotal images: {len(ds)}")
    real_count = sum(1 for item in ds if item["label"] == 1)
    print(f"  label=0 : {len(ds) - real_count}")
    print(f"  label=1 : {real_count}")


def download_videos(output_dir: str, subset: bool = False, max_per_class: int = 500):
    """
    Download FaceForensicsC23 videos using huggingface_hub.

    subset=True  — download only Real/ + Deepfakes/ folders (≈2× smaller),
                   then max_per_class limits training further at runtime.
    subset=False — download all 7 folders (~7 000 videos, several GB).
    """
    try:
        from huggingface_hub import snapshot_download, HfApi
    except ImportError:
        print("huggingface_hub is not installed. Run: uv add huggingface_hub")
        return

    os.makedirs(output_dir, exist_ok=True)

    if subset:
        # Download only Real + Deepfakes — balanced 1:1 base, ~2x smaller
        allow_patterns = ["Real/*.mp4", "Deepfakes/*.mp4"]
        est_size = "~400 MB"
        note = " (subset: Real + Deepfakes only)"
    else:
        allow_patterns = None
        est_size = "~several GB"
        note = " (full dataset)"

    print(f"\nDownloading bitmind/FaceForensicsC23{note} to '{output_dir}' ...")
    print(f"Estimated size: {est_size}. This may take a while.\n")

    path = snapshot_download(
        repo_id="bitmind/FaceForensicsC23",
        repo_type="dataset",
        local_dir=output_dir,
        allow_patterns=allow_patterns,
    )
    print(f"\nDownload complete. Files saved to: {path}")
    if subset:
        print(f"\nSubset downloaded: Real/ + Deepfakes/ (~1 000 videos each).")
        print(f"Training will use at most {max_per_class} videos per class (config.max_videos_per_class).")
    else:
        print("\nExpected folder structure:")
        print("  datasets/FaceForensicsC23/")
        print("  ├── Real/              (1 000 real videos)")
        print("  ├── Deepfakes/         (1 000 deepfake videos)")
        print("  ├── Face2Face/")
        print("  ├── FaceShifter/")
        print("  ├── FaceSwap/")
        print("  ├── NeuralTextures/")
        print("  └── DeepFakeDetection/")


def main_cli():
    parser = argparse.ArgumentParser(description="Dataset setup utility")
    parser.add_argument(
        "--check-labels", action="store_true",
        help="Verify HF image dataset label mapping"
    )
    parser.add_argument(
        "--videos", action="store_true",
        help="Download FaceForensicsC23 video dataset"
    )
    parser.add_argument(
        "--video-dir", default="datasets/FaceForensicsC23",
        help="Where to save the video dataset (default: datasets/FaceForensicsC23)"
    )
    parser.add_argument(
        "--subset", action="store_true",
        help="Download only Real + Deepfakes folders (~2x smaller, enough for cnn_lstm)"
    )
    args = parser.parse_args()

    if not args.check_labels and not args.videos:
        parser.print_help()
    else:
        if args.check_labels:
            check_image_labels()
        if args.videos:
            download_videos(args.video_dir, subset=args.subset)


if __name__ == "__main__":
    main_cli()
