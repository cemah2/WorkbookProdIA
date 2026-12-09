"""P16 lab · The TriVision images, from the cache of P08 (provided, nothing to write).

The cache ``/data/trivision/cache_64x48.pt`` was built in P08 (lab, step G:
``python trivision.py cache --dest /data/trivision``): the 2 521 TrashNet photos of the official
split (1 765 train, 378 val, 378 test), reduced to 64 × 48 pixels, as uint8 tensors.

Rules of this lab: the **validation** images decide (which recipe, which learning rate); the
**test** images are looked at once, at the very end, for the recipe that was chosen.
"""

from __future__ import annotations

from pathlib import Path

import torch

DEFAULT_CACHE = Path("/data/trivision/cache_64x48.pt")
CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
# per-channel mean and std of the training images (P08, trivision.py cache)
MEAN = torch.tensor([0.6718, 0.6391, 0.6049]).view(1, 3, 1, 1)
STD = torch.tensor([0.2004, 0.2006, 0.2237]).view(1, 3, 1, 1)


def load(cache: str | Path = DEFAULT_CACHE) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """{"train": (images, labels), "val": …, "test": …}: images (N, 3, 48, 64) uint8."""
    path = Path(cache).expanduser()
    if not path.exists():
        raise SystemExit(
            f"{path} not found: build it with P08's lab, step G "
            "(python trivision.py download, then cache, --dest /data/trivision)"
        )
    data = torch.load(path, weights_only=True)
    return {part: (data[part]["images"], data[part]["labels"]) for part in ("train", "val", "test")}


def normalize(images: torch.Tensor) -> torch.Tensor:
    """uint8 (N, 3, H, W) → float32, standardized with the training statistics."""
    return (images.float() / 255 - MEAN) / STD


def batches(
    images: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    generator: torch.Generator,
    augment: bool = True,
):
    """One epoch of shuffled, normalized batches (the last incomplete batch is dropped).

    The augmentation flips half of the images left-right (a horizontal mirror). Every random
    draw uses ``generator``: the same seed gives the same batches.
    """
    order = torch.randperm(len(images), generator=generator)
    for start in range(0, len(images) - batch_size + 1, batch_size):
        ids = order[start : start + batch_size]
        x = normalize(images[ids])
        if augment:
            flip = torch.rand(len(ids), generator=generator) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
        yield x, labels[ids]
