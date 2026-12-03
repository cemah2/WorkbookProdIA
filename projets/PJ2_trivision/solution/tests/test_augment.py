"""Contract of augment_batch (milestone J1)."""

import pytest
import torch

from trivision.augment import augment_batch


def batch(n: int = 16, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (n, 3, 12, 20), generator=g, dtype=torch.uint8)


def gen(seed: int = 1) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_shape_dtype_and_input_unchanged():
    images = batch()
    before = images.clone()
    out = augment_batch(images, gen())
    assert out.dtype == torch.uint8 and out.shape == images.shape
    assert torch.equal(images, before), "the input batch must not be modified"


def test_same_generator_state_same_output():
    assert torch.equal(augment_batch(batch(), gen(5)), augment_batch(batch(), gen(5)))
    assert not torch.equal(augment_batch(batch(), gen(5)), augment_batch(batch(), gen(6)))


def test_nothing_when_disabled():
    images = batch()
    assert torch.equal(augment_batch(images, gen(), flip=False, max_shift=0), images)


def test_flip_only_mirrors_about_half_of_the_images():
    images = batch(400)
    out = augment_batch(images, gen(), max_shift=0)
    same = (out == images).flatten(1).all(dim=1)
    mirrored = (out == images.flip(-1)).flatten(1).all(dim=1)
    assert bool((same | mirrored).all()), "each image is either unchanged or mirrored"
    assert 0.4 < mirrored.float().mean().item() < 0.6


def test_shift_only_moves_the_content_by_at_most_max_shift():
    images = batch(30)
    out = augment_batch(images, gen(), flip=False, max_shift=2)
    moved = 0
    for original, shifted in zip(images, out, strict=True):
        matches = [
            (dy, dx)
            for dy in range(-2, 3)
            for dx in range(-2, 3)
            if torch.equal(shifted[:, 2 + dy : 10 + dy, 2 + dx : 18 + dx], original[:, 2:10, 2:18])
        ]
        assert matches, "the centre of the image must reappear, moved by at most max_shift pixels"
        moved += (0, 0) not in matches
    assert moved > 10, "most images should be moved"


def test_bad_inputs():
    with pytest.raises(ValueError):
        augment_batch(batch().float(), gen())
    with pytest.raises(ValueError):
        augment_batch(batch(), gen(), max_shift=12)
