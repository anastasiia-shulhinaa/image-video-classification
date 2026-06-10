from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="RohanRamesh/ff-images-dataset",
    repo_type="dataset",
    local_dir="dataset/ff-images",
    allow_patterns="*.parquet"
)