"""The TriVision image data set: download, check, split, look, cache (P08 lab, step G).

TriVision's images come from TrashNet (G. Thung and M. Yang, Stanford CS 229, 2016; MIT
license): 2 527 photos of waste, one object on a white board, in six classes. This script
fetches a pinned revision, verifies its SHA-256 fingerprint, and prepares everything the
module and the PJ2 project need.

    python trivision.py download --dest /data/trivision     # 43 MB, then extracted
    python trivision.py check    --dest /data/trivision     # counts, sizes, duplicates
    python trivision.py split    --dest /data/trivision     # the fixed train/val/test split
    python trivision.py look     --dest /data/trivision     # look.png (and --scramble)
    python trivision.py cache    --dest /data/trivision     # small tensors for fast training

Fiche des données: see P08 §6.
"""

import argparse
import csv
import hashlib
import shutil
import sys
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

REVISION = "94cd17ebfd6702bf62281d3c89f22ff649815b46"  # Hugging Face dataset commit, 2023-06-02
URL = f"https://huggingface.co/datasets/garythung/trashnet/resolve/{REVISION}/dataset-resized.zip"
SHA256 = "c060e8abfe5d6de0578ca15be1ed8ad0794a865d333c3473d53d1d9ad6e38b8c"
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]  # alphabetical order
SPLIT_SEED = 2026
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
OFFICIAL_SPLIT = Path(__file__).with_name("trivision_split.csv")
CACHE_SIZE = (64, 48)  # width, height: the 4:3 shape of the photos, 8 times smaller


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(dest: Path) -> None:
    """Download the archive (once), check its fingerprint, extract the images."""
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "trashnet-resized.zip"
    if not archive.exists():
        partial = archive.with_suffix(".zip.part")
        print(f"downloading {URL}")
        with urllib.request.urlopen(URL, timeout=60) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out, length=1 << 20)
        partial.replace(archive)  # only a complete download gets the final name
    actual = sha256_of(archive)
    if actual != SHA256:
        sys.exit(f"SHA-256 mismatch for {archive}: expected {SHA256}, got {actual}; delete it "
                 "and download again")  # fmt: skip
    print(f"{archive.name}: {archive.stat().st_size} bytes, SHA-256 OK")
    images = dest / "images"
    if images.exists():
        print(f"{images} already exists: not extracted again")
        return
    kept = 0
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            parts = Path(info.filename).parts
            # skip the macOS leftovers (__MACOSX/, .DS_Store) and the folders themselves
            if info.is_dir() or parts[0] != "dataset-resized" or not info.filename.endswith(".jpg"):
                continue
            target = images / parts[1] / parts[-1]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(info))
            kept += 1
    print(f"extracted {kept} images into {images}")


def list_images(dest: Path) -> list[tuple[str, str]]:
    """(relative path, class) of every image, sorted: 'glass/glass1.jpg', 'glass'."""
    root = dest / "images"
    return sorted((str(p.relative_to(root)), p.parent.name) for p in root.glob("*/*.jpg"))


def find_conflicts(dest: Path) -> list[list[str]]:
    """Groups of byte-identical images; a group spanning several classes is a label conflict."""
    by_hash = defaultdict(list)
    for rel, _ in list_images(dest):
        by_hash[hashlib.sha256((dest / "images" / rel).read_bytes()).hexdigest()].append(rel)
    return [sorted(group) for group in by_hash.values() if len(group) > 1]


def check(dest: Path) -> None:
    files = list_images(dest)
    counts = Counter(label for _, label in files)
    print(f"{len(files)} images; per class: {dict(sorted(counts.items()))}")
    sizes, modes = Counter(), Counter()
    for rel, _ in files:
        with Image.open(dest / "images" / rel) as image:
            sizes[image.size] += 1
            modes[image.mode] += 1
    print(f"sizes (width, height): {dict(sizes)}; modes: {dict(modes)}")
    groups = find_conflicts(dest)
    print(f"{len(groups)} groups of identical files:")
    for group in groups:
        classes = {rel.split("/")[0] for rel in group}
        kind = "LABEL CONFLICT" if len(classes) > 1 else "duplicate"
        print(f"   {kind}: {', '.join(group)}")


def make_split(dest: Path) -> list[tuple[str, str, str]]:
    """Stratified split (70/15/15 per class), seed SPLIT_SEED, without conflicting images."""
    excluded = {rel for group in find_conflicts(dest) for rel in group}
    by_class = defaultdict(list)
    for rel, label in list_images(dest):
        if rel not in excluded:
            by_class[label].append(rel)
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    rows = []
    for label in CLASSES:
        files = by_class[label]
        order = torch.randperm(len(files), generator=generator).tolist()
        n_val = round(len(files) * FRACTIONS["val"])
        n_test = round(len(files) * FRACTIONS["test"])
        for rank, k in enumerate(order):
            split = "val" if rank < n_val else "test" if rank < n_val + n_test else "train"
            rows.append((files[k], label, split))
    return sorted(rows)


def split(dest: Path, out: Path) -> None:
    rows = make_split(dest)
    with open(out, "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")  # the same bytes on every system
        writer.writerow(["file", "label", "split"])
        writer.writerows(rows)
    table = Counter((label, part) for _, label, part in rows)
    for part in FRACTIONS:
        print(f"{part:5s}: {sum(table[(c, part)] for c in CLASSES):5d}  "
              + "  ".join(f"{c} {table[(c, part)]}" for c in CLASSES))  # fmt: skip
    if OFFICIAL_SPLIT.exists() and out.resolve() != OFFICIAL_SPLIT.resolve():
        same = out.read_bytes() == OFFICIAL_SPLIT.read_bytes()
        print(f"identical to the official split {OFFICIAL_SPLIT.name}: {same}")


def read_split(path: Path = OFFICIAL_SPLIT) -> list[tuple[str, int, str]]:
    """(file, class index, split) rows of a split file."""
    with open(path, newline="") as handle:
        return [(r["file"], CLASSES.index(r["label"]), r["split"]) for r in csv.DictReader(handle)]


class TriVisionImages(Dataset):
    """Map-style dataset that decodes each JPEG when asked: ``(image (3, H, W) uint8, label)``."""

    def __init__(self, dest: Path, part: str, size: tuple[int, int] = CACHE_SIZE) -> None:
        self.root = Path(dest) / "images"
        self.items = [(f, y) for f, y, s in read_split() if s == part]
        self.size = size

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        rel, label = self.items[index]
        with Image.open(self.root / rel) as image:
            small = image.convert("RGB").resize(self.size, Image.Resampling.BILINEAR)
            pixels = torch.from_numpy(np.asarray(small).copy())  # (H, W, 3): Pillow's order
        return pixels.permute(2, 0, 1).contiguous(), label  # (3, H, W): PyTorch's order


def cache(dest: Path) -> None:
    """Decode every image once, keep uint8 tensors (N, 3, 48, 64) per split in one file."""
    started = time.perf_counter()
    tensors = {}
    for part in FRACTIONS:
        dataset = TriVisionImages(dest, part)
        images = torch.stack([dataset[i][0] for i in range(len(dataset))])
        labels = torch.tensor([label for _, label in dataset.items])
        tensors[part] = {"images": images, "labels": labels}
    path = dest / f"cache_{CACHE_SIZE[0]}x{CACHE_SIZE[1]}.pt"
    torch.save(tensors, path)
    seconds = time.perf_counter() - started
    print(f"{path}: {path.stat().st_size / 1e6:.1f} MB in {seconds:.1f} s; shapes: "
          + ", ".join(f"{p} {tuple(t['images'].shape)}" for p, t in tensors.items()))  # fmt: skip
    train = tensors["train"]["images"].float() / 255
    mean = train.mean(dim=(0, 2, 3))
    std = train.std(dim=(0, 2, 3))
    print(f"train mean per channel (R, G, B): {[round(v, 4) for v in mean.tolist()]}; "
          f"std: {[round(v, 4) for v in std.tolist()]}")  # fmt: skip


def look(dest: Path, scramble: bool) -> None:
    import matplotlib  # noqa: PLC0415 (only this command draws)

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    dataset = TriVisionImages(dest, "train", size=(128, 96))
    picks = [k * len(dataset) // 24 for k in range(24)]
    fig, axes = plt.subplots(4, 6, figsize=(12, 7))
    for ax, k in zip(axes.flat, picks, strict=True):
        image, label = dataset[k]  # (3, H, W), what a convolution expects
        if scramble:  # the bug of P08.15: (H, W, 3) data re-cut by reshape instead of permute
            image = image.permute(1, 2, 0).reshape(3, 96, 128)
        ax.imshow(image.permute(1, 2, 0).numpy())  # Matplotlib wants (H, W, 3)
        ax.set_title(CLASSES[label], fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    name = "look_scrambled.png" if scramble else "look.png"
    fig.savefig(name, dpi=90)
    print(f"figure: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="TriVision images (P08 lab, step G)")
    parser.add_argument("command", choices=["download", "check", "split", "look", "cache"])
    parser.add_argument("--dest", type=Path, default=Path("/data/trivision"))
    parser.add_argument("--out", type=Path, default=Path("my_split.csv"), help="for split")
    parser.add_argument("--scramble", action="store_true", help="for look")
    args = parser.parse_args()
    if args.command == "download":
        download(args.dest)
    elif args.command == "check":
        check(args.dest)
    elif args.command == "split":
        split(args.dest, args.out)
    elif args.command == "look":
        look(args.dest, args.scramble)
    else:
        cache(args.dest)


if __name__ == "__main__":
    main()
