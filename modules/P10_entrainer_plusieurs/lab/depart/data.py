"""TriVision data for P09 and P10: download, cache at any size, two Datasets (copy of P09's).

The same images and the same fixed split as P08 (trivision_split.csv, a copy of P08's):

    python data.py download --dest /data/trivision          # only on a new machine (Kaggle)
    python data.py cache --dest /data/trivision --size 128x96
    python data.py decode --dest /data/trivision            # cost of one JPEG, two ways

Two ways to serve the training images:
- ``JpegImages`` decodes each JPEG (512 x 384) at every epoch, then shrinks it;
- ``CachedImages`` reads a uint8 tensor prepared once by ``cache``.
Both return uint8 images (3, H, W): the normalization is done on whole batches, on the
device, by ``normalize`` (one operation per batch, and 4 times fewer bytes to transfer).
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

REVISION = "94cd17ebfd6702bf62281d3c89f22ff649815b46"  # Hugging Face dataset commit (P08 §6)
URL = f"https://huggingface.co/datasets/garythung/trashnet/resolve/{REVISION}/dataset-resized.zip"
SHA256 = "c060e8abfe5d6de0578ca15be1ed8ad0794a865d333c3473d53d1d9ad6e38b8c"
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
SPLIT = Path(__file__).with_name("trivision_split.csv")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(dest: Path) -> None:
    """Download the archive once, check its fingerprint, extract the images (as in P08)."""
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "trashnet-resized.zip"
    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        print(f"downloading {URL}")
        with urllib.request.urlopen(URL, timeout=60) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out, length=1 << 20)
        partial.replace(archive)
    if sha256_of(archive) != SHA256:
        sys.exit(f"SHA-256 mismatch for {archive}: delete it and download again")
    print(f"{archive.name}: SHA-256 OK")
    images = dest / "images"
    if images.exists():
        print(f"{images} already exists: not extracted again")
        return
    kept = 0
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            parts = Path(info.filename).parts
            if info.is_dir() or parts[0] != "dataset-resized" or not info.filename.endswith(".jpg"):
                continue
            target = images / parts[1] / parts[-1]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(info))
            kept += 1
    print(f"extracted {kept} images into {images}")


def read_split(part: str) -> list[tuple[str, int]]:
    """(relative file, class index) of one part of the official split: train, val or test."""
    with open(SPLIT, newline="") as handle:
        return [
            (r["file"], CLASSES.index(r["label"]))
            for r in csv.DictReader(handle)
            if r["split"] == part
        ]


def parse_size(text: str) -> tuple[int, int]:
    """'128x96' -> (128, 96): width, then height, like Pillow."""
    width, height = (int(v) for v in text.lower().split("x"))
    return width, height


def decode(path: Path, size: tuple[int, int], draft: bool) -> torch.Tensor:
    """One JPEG -> uint8 tensor (3, H, W). ``draft``: let the JPEG decoder shrink first."""
    with Image.open(path) as image:
        if draft:
            # a JPEG can be decoded directly at 1/2, 1/4 or 1/8 of its size (the decoder
            # skips the fine details): Pillow picks the smallest scale still >= size
            image.draft("RGB", size)
        small = image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
        pixels = torch.from_numpy(np.asarray(small).copy())  # (H, W, 3): Pillow's order
    return pixels.permute(2, 0, 1).contiguous()  # (3, H, W): PyTorch's order


class JpegImages(Dataset):
    """Decode each JPEG when asked: ``(image (3, H, W) uint8, label)``."""

    def __init__(
        self, dest: str | Path, part: str, size: tuple[int, int], draft: bool = False
    ) -> None:
        self.root = Path(dest) / "images"
        self.items = read_split(part)
        self.size = size
        self.draft = draft

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        rel, label = self.items[index]
        return decode(self.root / rel, self.size, self.draft), label


class CachedImages(Dataset):
    """The images of one part, decoded once by ``cache``: ``(image (3, H, W) uint8, label)``."""

    def __init__(self, path: str | Path, part: str) -> None:
        tensors = torch.load(path)
        self.images = tensors[part]["images"]
        self.labels = tensors[part]["labels"]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[index], self.labels[index]


# Per channel (R, G, B), of the training images at 128x96 (printed by "cache").
MEAN = (0.6718, 0.6392, 0.6049)
STD = (0.2044, 0.2045, 0.2271)


def normalize(images: torch.Tensor) -> torch.Tensor:
    """uint8 batch (N, 3, H, W) on any device -> normalized float32 batch, on that device."""
    mean = torch.tensor(MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=images.device).view(1, 3, 1, 1)
    return (images.float() / 255 - mean) / std


def cache(dest: Path, size: tuple[int, int]) -> None:
    """Decode every image once into uint8 tensors (N, 3, H, W), per part, in one file."""
    started = time.perf_counter()
    tensors = {}
    for part in ("train", "val", "test"):
        dataset = JpegImages(dest, part, size)
        images = torch.stack([dataset[i][0] for i in range(len(dataset))])
        labels = torch.tensor([label for _, label in dataset.items])
        tensors[part] = {"images": images, "labels": labels}
    path = dest / f"cache_{size[0]}x{size[1]}.pt"
    torch.save(tensors, path)
    seconds = time.perf_counter() - started
    print(f"{path}: {path.stat().st_size / 1e6:.1f} MB in {seconds:.1f} s; train "
          f"{tuple(tensors['train']['images'].shape)}")  # fmt: skip
    train = tensors["train"]["images"].float() / 255
    mean, std = train.mean(dim=(0, 2, 3)), train.std(dim=(0, 2, 3))
    print(f"train mean (R, G, B): {[round(v, 4) for v in mean.tolist()]}; "
          f"std: {[round(v, 4) for v in std.tolist()]}")  # fmt: skip


def time_decoding(dest: Path, size: tuple[int, int], n: int = 300) -> None:
    """Average cost of one image, full decoding then draft decoding (second pass, warm disk)."""
    files = [dest / "images" / rel for rel, _ in read_split("train")[:n]]
    for _ in range(2):  # the first pass also reads the files from the disk
        results = {}
        for draft in (False, True):
            started = time.perf_counter()
            for f in files:
                decode(f, size, draft)
            results[draft] = (time.perf_counter() - started) / len(files) * 1e3
    print(f"{len(files)} JPEG (512x384) -> {size[0]}x{size[1]}: full decoding {results[False]:.2f} "
          f"ms "
          f"per image, draft decoding {results[True]:.2f} ms per image")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description="TriVision data for P09")
    parser.add_argument("command", choices=["download", "cache", "decode"])
    parser.add_argument("--dest", type=Path, default=Path("/data/trivision"))
    parser.add_argument("--size", type=parse_size, default=(128, 96), help="WIDTHxHEIGHT")
    args = parser.parse_args()
    if args.command == "download":
        download(args.dest)
    elif args.command == "cache":
        cache(args.dest, args.size)
    else:
        time_decoding(args.dest, args.size)


if __name__ == "__main__":
    main()
