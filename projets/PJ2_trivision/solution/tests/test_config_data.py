"""The configuration and the data (provided code: these tests pass from the start)."""

import pytest
import torch

from trivision.config import load_config, parse_size, with_overrides
from trivision.data import CLASSES, PARTS, CachedImages, normalize, read_split


def test_default_configuration_and_overrides(config_path):
    cfg = load_config(config_path, ["train.epochs=3", "train.lr=3e-3", "train.amp=true"])
    assert (cfg.train.epochs, cfg.train.lr, cfg.train.amp) == (3, 0.003, True)
    assert cfg.flat()["model.name"] == "resnet18_pretrained"
    assert with_overrides(cfg, ["model.name=trinet"]).model.name == "trinet"


@pytest.mark.parametrize(
    "override", ["train.epoch=3", "model.name=vgg", "train.warmup_epochs=99", "data.size=128", "x"]
)
def test_bad_overrides_are_refused(config_path, override):
    with pytest.raises(ValueError):
        load_config(config_path, [override])


def test_one_epoch_needs_no_warmup(config_path):
    with pytest.raises(ValueError, match="train.warmup_epochs=0"):
        load_config(config_path, ["train.epochs=1"])
    assert load_config(config_path, ["train.epochs=1", "train.warmup_epochs=0"]).train.epochs == 1


def test_parse_size():
    assert parse_size("128x96") == (128, 96)
    with pytest.raises(ValueError):
        parse_size("0x96")


def test_fixed_split():
    parts = {part: read_split(part) for part in PARTS}
    assert [len(parts[p]) for p in PARTS] == [1765, 378, 378]
    files = [f for items in parts.values() for f, _ in items]
    assert len(files) == len(set(files))  # no image in two parts
    assert {label for items in parts.values() for _, label in items} == set(range(len(CLASSES)))


def test_cached_images_and_normalize(tiny_root):
    dataset = CachedImages(tiny_root / "cache_32x24.pt", "val")
    image, label = dataset[0]
    assert (len(dataset), image.dtype, tuple(image.shape)) == (18, torch.uint8, (3, 24, 32))
    batch = normalize(torch.full((2, 3, 4, 4), 255, dtype=torch.uint8), (0.5,) * 3, (0.25,) * 3)
    assert torch.allclose(batch, torch.full((2, 3, 4, 4), 2.0))
    assert int(label) == 0
