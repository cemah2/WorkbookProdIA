"""A run interrupted then resumed ends exactly like an uninterrupted run (milestones J2 and J3)."""

import csv

import pytest
import torch

from trivision import train
from trivision.checkpoint import load_checkpoint

from .conftest import fast_overrides


def history(run_dir):
    with open(run_dir / "history.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    volatile = ("images_per_second", "data_share", "seconds")  # timings differ, of course
    return [{k: v for k, v in row.items() if k not in volatile} for row in rows]


@pytest.mark.parametrize("augment", [True, False])
def test_interrupted_then_resumed_equals_straight(tiny_root, tmp_path, config_path, augment):
    runs = tmp_path / "runs"
    extra = {"train.augment": augment}
    straight = train.main(["--config", str(config_path),
                           *fast_overrides(tiny_root, runs, "straight", **extra)])  # fmt: skip
    cut = train.main(["--config", str(config_path), "--stop-after", "2",
                      *fast_overrides(tiny_root, runs, "cut", **extra)])  # fmt: skip
    assert not (cut / "summary.json").exists(), "an interrupted run has no summary"
    assert load_checkpoint(cut / "last.pt")["epoch"] == 1, "last.pt holds the 2nd epoch (index 1)"
    train.main(["--resume", str(cut)])
    a, b = load_checkpoint(straight / "last.pt"), load_checkpoint(cut / "last.pt")
    for name, tensor in a["model"].items():
        assert torch.equal(tensor, b["model"][name]), f"{name} differs after the resume"
    assert history(straight) == history(cut)
    assert (cut / "summary.json").exists()


def test_frozen_backbone_then_fine_tuning(tiny_root, tmp_path, config_path, monkeypatch):
    """resnet18_pretrained: the backbone does not move while frozen, then it learns."""
    torch.manual_seed(7)
    fake = tmp_path / "fake-imagenet.pth"
    from torchvision.models import resnet18

    torch.save(resnet18(weights=None).state_dict(), fake)
    monkeypatch.setattr(train, "download_weights", lambda directory: fake)
    runs = tmp_path / "runs"
    extra = {"model.name": "resnet18_pretrained", "model.freeze_epochs": 1, "train.epochs": 2}
    run_dir = train.main(["--config", str(config_path), "--stop-after", "1",
                          *fast_overrides(tiny_root, runs, "r18", **extra)])  # fmt: skip
    after_frozen = load_checkpoint(run_dir / "last.pt")["model"]
    original = torch.load(fake, weights_only=True)
    assert torch.equal(after_frozen["conv1.weight"], original["conv1.weight"])
    train.main(["--resume", str(run_dir)])
    tuned = load_checkpoint(run_dir / "last.pt")["model"]
    assert not torch.equal(tuned["conv1.weight"], original["conv1.weight"])
