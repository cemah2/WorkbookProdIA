"""TriVision's data: TrashNet at a fixed revision, the fixed split of P08, uint8 caches.

    python -m trivision.data download --root /data/trivision
    python -m trivision.data cache --root /data/trivision --size 128x96

The archive is checked by its SHA-256 before use; the images of each part (train, val, test)
are decoded once into a uint8 tensor (N, 3, H, W) saved in ``cache_<W>x<H>.pt``. Batches are
normalized on their device by ``normalize`` (one operation per batch, P09 §3).
"""

import argparse
import csv
import hashlib
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from trivision.config import parse_size

REVISION = "94cd17ebfd6702bf62281d3c89f22ff649815b46"  # Hugging Face dataset commit (P08)
URL = f"https://huggingface.co/datasets/garythung/trashnet/resolve/{REVISION}/dataset-resized.zip"
ARCHIVE_SHA256 = "c060e8abfe5d6de0578ca15be1ed8ad0794a865d333c3473d53d1d9ad6e38b8c"
CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
PARTS = ("train", "val", "test")
SPLIT = Path(__file__).with_name("trivision_split.csv")  # 1765 / 378 / 378 images (P08)

# Per channel (R, G, B): TriVision's training images (from-scratch models), and ImageNet's
# (the statistics the pretrained weights were trained with: fine-tuning must keep them).
TRIVISION_MEAN, TRIVISION_STD = (0.6718, 0.6392, 0.6049), (0.2044, 0.2045, 0.2271)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(root: Path) -> Path:
    """Download the archive once, check its SHA-256, extract the JPEG files into root/images."""
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "trashnet-resized.zip"
    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        print(f"downloading {URL}")
        with urllib.request.urlopen(URL, timeout=60) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out, length=1 << 20)
        partial.replace(archive)
    if sha256_of(archive) != ARCHIVE_SHA256:
        sys.exit(f"SHA-256 mismatch for {archive}: delete it and download again")
    print(f"{archive.name}: SHA-256 OK")
    images = root / "images"
    if not images.exists():
        kept = 0
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                parts = Path(info.filename).parts
                if info.is_dir() or parts[0] != "dataset-resized" or not parts[-1].endswith(".jpg"):
                    continue
                target = images / parts[1] / parts[-1]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(info))
                kept += 1
        print(f"extracted {kept} images into {images}")
    return images


def read_split(part: str, split: Path = SPLIT) -> list[tuple[str, int]]:
    """(relative file, class index) of one part of the fixed split: train, val or test."""
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}, got {part!r}")
    with open(split, newline="") as handle:
        return [(r["file"], CLASSES.index(r["label"])) for r in csv.DictReader(handle)
                if r["split"] == part]  # fmt: skip


def decode(path: Path, size: tuple[int, int]) -> torch.Tensor:
    """One JPEG -> uint8 tensor (3, H, W), shrunk to size = (width, height)."""
    with Image.open(path) as image:
        small = image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
        pixels = torch.from_numpy(np.asarray(small).copy())  # (H, W, 3): Pillow's order
    return pixels.permute(2, 0, 1).contiguous()  # (3, H, W): PyTorch's order


def cache_path(root: str | Path, size: str) -> Path:
    width, height = parse_size(size)
    return Path(root).expanduser() / f"cache_{width}x{height}.pt"


def build_cache(root: Path, size: str) -> Path:
    """Decode every image of the split once, into one file of uint8 tensors per part."""
    started = time.perf_counter()
    width_height = parse_size(size)
    tensors = {}
    for part in PARTS:
        items = read_split(part)
        images = torch.stack([decode(root / "images" / rel, width_height) for rel, _ in items])
        tensors[part] = {"images": images, "labels": torch.tensor([y for _, y in items])}
    path = cache_path(root, size)
    torch.save(tensors, path)
    print(f"{path}: {path.stat().st_size / 1e6:.1f} MB in {time.perf_counter() - started:.1f} s")
    return path


class CachedImages(Dataset):
    """One part of a cache: ``(image (3, H, W) uint8, label)``."""

    def __init__(self, path: str | Path, part: str) -> None:
        tensors = torch.load(path, weights_only=True)
        self.images: torch.Tensor = tensors[part]["images"]
        self.labels: torch.Tensor = tensors[part]["labels"]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[index], self.labels[index]


def normalize(images: torch.Tensor, mean: tuple, std: tuple) -> torch.Tensor:
    """uint8 batch (N, 3, H, W) on any device -> normalized float32 batch, on that device."""
    m = torch.tensor(mean, device=images.device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=images.device).view(1, 3, 1, 1)
    return (images.float() / 255 - m) / s


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="TriVision's data")
    parser.add_argument("command", choices=["download", "cache"])
    parser.add_argument("--root", type=Path, default=Path("/data/trivision"))
    parser.add_argument("--size", default="128x96", help="WIDTHxHEIGHT of the cache")
    args = parser.parse_args(argv)
    if args.command == "download":
        download(args.root.expanduser())
    else:
        build_cache(args.root.expanduser(), args.size)


if __name__ == "__main__":
    main()
