"""Download data files only. Never import or run code from a dataset."""
import hashlib
import shutil
import time
import urllib.request
import pyarrow.parquet as pq

# Repository, fixed revision, filename and file checksum from Hugging Face.
FILES = {
    "daily": ("HuggingFaceTB/everyday-conversations-llama3.1-2k",
        "14f543216b9ba42b6b951dc5bd199460d193b162", "data/train_sft-00000-of-00001.parquet",
        "4750214d12b4b92d07fca953e0b5cc59e313c575282d08b605c639aa87531daa"),
    "mbpp": ("google-research-datasets/mbpp",
        "4bb6404fdc6cacfda99d4ac4205087b89d32030c", "full/train-00000-of-00001.parquet",
        "09d125ca31edacb7800be8c67c45abff618faf0214ff551291817d06bdb914ae"),
    "stories": ("roneneldan/TinyStories",
        "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64", "data/train-00000-of-00004-2d5a1467fff1081b.parquet",
        "77cf780cebe52b6e83e3a2ac84bc56d8059363113e41d17a023f1d8b2ed0fc0b"),
    "smol": ("HuggingFaceTB/smol-smoltalk",
        "f73fe857d519ff6ac5af2ea67c4d3834da7b8bcc", "data/train-00000-of-00004.parquet",
        "498cd4580014f42c40cfde066573564ed28e3e1548a5566715b615f5ea932856"),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, (repo, version, file, expected) in FILES.items():
        destination = folder / (name + ".parquet")
        if destination.exists() and digest(destination) == expected:
            continue
        print("Downloading", repo, flush=True)
        url = f"https://huggingface.co/datasets/{repo}/resolve/{version}/{file}"
        partial = destination.with_suffix(".part")
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as f:
                    shutil.copyfileobj(response, f, length=1024 * 1024)
                if digest(partial) != expected:
                    raise ValueError("Incomplete file: " + name)
                partial.replace(destination)
                break
            except (OSError, ValueError) as error:
                if attempt == 2:
                    raise RuntimeError(f"Download failed for {name}. Run this cell again.") from error
                time.sleep(3 * (attempt + 1))
    print("All source files verified.")


def records(folder, name, columns):
    table = pq.ParquetFile(folder / (name + ".parquet"))
    for batch in table.iter_batches(batch_size=512, columns=columns):
        yield from batch.to_pylist()
