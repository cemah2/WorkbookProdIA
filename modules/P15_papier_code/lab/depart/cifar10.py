"""P15 lab · CIFAR-10, downloaded once, checked, decoded and cached (provided, nothing to write).

    python cifar10.py                 # download (143 MB), check the SHA-256, build the cache
    python cifar10.py --root ~/data   # elsewhere

Where the data comes from (P15 §6): the Parquet files of the Hugging Face dataset
``uoft-cs/cifar10``, at a pinned revision. They hold the 60,000 images of the official archive
of the University of Toronto as PNG bytes; at the generation, the test set was checked identical
image by image to the official archive, and the training set holds the same 50,000 images
(in another order). Parquet + PNG means no ``pickle`` to load (the official Python archive is
pickled, P06 §1 explains why we avoid that).

The cache ``cifar10_uint8.npz`` (184 MB, NumPy's format, loaded without pickle) holds
x_train (50000, 32, 32, 3) uint8, y_train (50000,) int64, x_test (10000, 32, 32, 3) and y_test.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torchvision.io import decode_png

REVISION = "0b2714987fa478483af9968de7c934580d0bb9a2"
BASE = f"https://huggingface.co/datasets/uoft-cs/cifar10/resolve/{REVISION}/plain_text"
FILES = {
    "train": (
        "train-00000-of-00001.parquet",
        "8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883",
    ),
    "test": (
        "test-00000-of-00001.parquet",
        "841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de",
    ),
}
CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
CACHE = "cifar10_uint8.npz"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(root: Path, split: str) -> Path:
    """Download one Parquet file once (``.part`` while it downloads) and check its SHA-256."""
    name, expected = FILES[split]
    path = root / f"cifar10-{split}.parquet"
    if not path.exists():
        partial = path.with_suffix(".part")
        print(f"downloading {BASE}/{name}")
        with urllib.request.urlopen(f"{BASE}/{name}", timeout=60) as response:
            with open(partial, "wb") as out:
                shutil.copyfileobj(response, out, length=1 << 20)
        partial.replace(path)
    if sha256_of(path) != expected:
        raise SystemExit(f"SHA-256 mismatch for {path}: delete it and download again")
    print(f"{path.name}: {path.stat().st_size:,} bytes, SHA-256 OK")
    return path


def decode(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Decode the PNG images of a Parquet file: (N, 32, 32, 3) uint8 and (N,) int64 labels."""
    table = pq.read_table(path)
    images = table.column("img").to_pylist()  # [{"bytes": b"\x89PNG…", "path": …}, …]
    # decode_png takes the bytes of the file as a uint8 tensor and returns (3, 32, 32): CHW
    x = np.stack(
        [
            decode_png(torch.frombuffer(bytearray(d["bytes"]), dtype=torch.uint8))
            .permute(1, 2, 0)
            .numpy()
            for d in images
        ]
    )
    y = np.asarray(table.column("label").to_pylist(), dtype=np.int64)
    return x, y


def load_cifar10(root: str | Path = "data") -> dict[str, np.ndarray]:
    """Return {"x_train", "y_train", "x_test", "y_test"}, building the cache the first time."""
    root = Path(root).expanduser()
    cache = root / CACHE
    if not cache.exists():
        root.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for split in ("train", "test"):
            x, y = decode(download(root, split))
            arrays[f"x_{split}"], arrays[f"y_{split}"] = x, y
        np.savez(cache.with_suffix(".tmp.npz"), **arrays)
        cache.with_suffix(".tmp.npz").replace(cache)
        print(f"cache written: {cache} ({cache.stat().st_size / 1e6:.0f} MB)")
    with np.load(cache) as data:  # allow_pickle=False by default: plain arrays only
        return {key: data[key] for key in data.files}


def stratified_subset(labels: np.ndarray, per_class: int, seed: int = 0) -> np.ndarray:
    """Indices of ``per_class`` examples of each class, drawn at random (fixed by ``seed``)."""
    rng = np.random.default_rng(seed)
    picked = [rng.permutation(np.flatnonzero(labels == c))[:per_class] for c in np.unique(labels)]
    return np.sort(np.concatenate(picked))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="data", help="folder of the downloads and the cache")
    args = parser.parse_args()
    data = load_cifar10(args.root)
    for key, value in data.items():
        print(f"{key}: {value.shape} {value.dtype}")
    counts = np.bincount(data["y_train"], minlength=10)
    print("train images per class:", dict(zip(CLASSES, counts.tolist(), strict=True)))
    mean = data["x_train"].reshape(-1, 3).mean(axis=0) / 255
    std = data["x_train"].reshape(-1, 3).std(axis=0) / 255
    print(f"channel mean {np.round(mean, 4).tolist()}, std {np.round(std, 4).tolist()}")


if __name__ == "__main__":
    main()
