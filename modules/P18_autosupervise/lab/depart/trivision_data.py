"""P18 lab · The TriVision images (provided, nothing to write).

Two forms of the same 2 521 TrashNet photos, with the official split of P08 (1 765 train,
378 val, 378 test; ``trivision_split.csv``, identical to P08's):

- the small cache ``/data/trivision/cache_64x48.pt`` built in P08 (lab, step G): uint8
  tensors (N, 3, 48, 64), for the networks we train ourselves on the CPU (SimCLR, TriNet);
- the original JPEG files ``/data/trivision/images/<class>/<name>.jpg`` (512 × 384), for the
  foundation models, which want 224 × 224 images.

Rules of this lab: the labels of the **training** images decide everything (which weight
decay for the probe, by cross-validation); the **validation** images measure; the **test**
images are not used in P18 (they are kept for the rigorous study of PJ4).
"""

from __future__ import annotations

import csv
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = Path("/data/trivision")
SPLIT_FILE = HERE / "trivision_split.csv"
CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
# per-channel mean and std of the training images (P08, trivision.py cache)
MEAN = torch.tensor([0.6718, 0.6391, 0.6049]).view(1, 3, 1, 1)
STD = torch.tensor([0.2004, 0.2006, 0.2237]).view(1, 3, 1, 1)


def load_cache(data: str | Path = DEFAULT_DATA) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """{"train": (images, labels), "val": …, "test": …}: images (N, 3, 48, 64) uint8."""
    path = Path(data).expanduser() / "cache_64x48.pt"
    if not path.exists():
        raise SystemExit(
            f"{path} not found: build it with P08's lab, step G (python trivision.py download, "
            "then cache, --dest /data/trivision), or give its folder with --data"
        )
    tensors = torch.load(path, weights_only=True)
    return {
        part: (tensors[part]["images"], tensors[part]["labels"])
        for part in ("train", "val", "test")
    }


def normalize(images: torch.Tensor) -> torch.Tensor:
    """uint8 or float in [0, 1] (N, 3, H, W) → float32 standardized with the training statistics."""
    x = images.float() / 255 if images.dtype == torch.uint8 else images.float()
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def pick_device(name: str = "auto") -> torch.device:
    """ "auto": the GPU if there is one (Kaggle), else the CPU (the VM dev)."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def image_files(part: str, data: str | Path = DEFAULT_DATA) -> tuple[list[Path], torch.Tensor]:
    """The JPEG paths and the labels of one part ("train", "val" or "test"), in the split order.

    The order is the one of the cache: row i of ``load_cache()[part]`` is file i here.
    """
    root = Path(data).expanduser() / "images"
    if not root.is_dir():
        raise SystemExit(
            f"{root} not found: download TrashNet with P08's lab, step G, or give its folder "
            "with --data"
        )
    with open(SPLIT_FILE, newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == part]
    files = [root / r["file"] for r in rows]
    labels = torch.tensor([CLASSES.index(r["label"]) for r in rows])
    return files, labels


def label_subset(labels: torch.Tensor, fraction: float, seed: int = 0) -> torch.Tensor:
    """Indices of a stratified random subset: ``fraction`` of the images of EACH class.

    Each class keeps ``max(1, round(fraction * count))`` images, drawn without replacement
    with a generator seeded by ``seed``; the indices are returned sorted. With fraction 0.1,
    the 1 765 training images give 178 labeled images (rounded per class; the others stay
    unlabeled).
    """
    if not 0 < fraction <= 1:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    generator = torch.Generator().manual_seed(seed)
    chosen = []
    for c in range(int(labels.max()) + 1):
        ids = torch.nonzero(labels == c).flatten()
        keep = max(1, round(fraction * len(ids)))
        chosen.append(ids[torch.randperm(len(ids), generator=generator)[:keep]])
    return torch.cat(chosen).sort().values


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    data = load_cache(parser.parse_args().data)
    for part, (images, labels) in data.items():
        counts = torch.bincount(labels, minlength=len(CLASSES)).tolist()
        print(
            f"{part:5s}: {tuple(images.shape)}, per class {dict(zip(CLASSES, counts, strict=True))}"
        )
    for fraction in (0.05, 0.1, 0.25, 1.0):
        subset = label_subset(data["train"][1], fraction)
        print(f"fraction {fraction:4.2f}: {len(subset)} labeled training images")
