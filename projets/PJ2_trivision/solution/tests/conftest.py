"""Shared fixtures: a tiny synthetic TriVision (no download, no real data), fast settings."""

from pathlib import Path

import pytest
import torch

from trivision.data import CLASSES

TINY_SIZE = "32x24"
COUNTS = {"train": 48, "val": 18, "test": 18}


def make_images(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 images (n, 3, 24, 32) whose colour depends on the class: a model can learn them."""
    g = torch.Generator().manual_seed(seed)
    labels = torch.arange(n) % len(CLASSES)
    base = torch.linspace(30, 220, len(CLASSES))[labels].view(n, 1, 1, 1)
    channel = torch.tensor([1.0, 0.7, 0.4]).view(1, 3, 1, 1)
    noise = torch.randint(-25, 26, (n, 3, 24, 32), generator=g)
    images = (base * channel + noise).clamp(0, 255).to(torch.uint8)
    return images, labels


@pytest.fixture
def tiny_root(tmp_path: Path) -> Path:
    """A data folder with cache_32x24.pt: 48 training, 18 validation and 18 test images."""
    tensors = {}
    for i, (part, n) in enumerate(COUNTS.items()):
        images, labels = make_images(n, seed=i)
        tensors[part] = {"images": images, "labels": labels}
    root = tmp_path / "data"
    root.mkdir()
    torch.save(tensors, root / f"cache_{TINY_SIZE}.pt")
    return root


def fast_overrides(root: Path, runs: Path, name: str, **extra: object) -> list[str]:
    """Overrides of conf/train.yaml for a training of a few seconds on the tiny data."""
    values = {
        "data.root": str(root),
        "data.size": TINY_SIZE,
        "model.name": "trinet",
        "train.epochs": 4,
        "train.batch_size": 8,
        "train.base_batch": 8,
        "train.lr": 3e-3,
        "train.warmup_epochs": 1,
        "train.threads": 1,
        "run.dir": str(runs),
        "run.name": name,
        **extra,
    }
    return [f"{key}={value}" for key, value in values.items()]


@pytest.fixture
def config_path() -> Path:
    return Path(__file__).resolve().parents[1] / "conf" / "train.yaml"
