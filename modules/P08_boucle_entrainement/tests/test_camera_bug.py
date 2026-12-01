"""Tests of P08.15 (modules/P08_boucle_entrainement/katas/camera_bug.py).

Oracle: the formula of the docstring, applied pixel by pixel with NumPy."""

import numpy as np
import pytest
import torch


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


MEAN, STD = (0.6, 0.5, 0.4), (0.2, 0.25, 0.3)


def images(n: int = 2, h: int = 5, w: int = 7, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=(n, h, w, 3), dtype=np.uint8)


def test_every_pixel_lands_in_its_place(kata):
    convert = kata("camera_bug").to_model_input
    raw = images()
    out = convert(raw, MEAN, STD)
    if tuple(out.shape) != (2, 3, 5, 7) or out.dtype != torch.float32:
        fail(
            f"forme et type : attendu (2, 3, 5, 7) en float32, obtenu {tuple(out.shape)} en "
            f"{out.dtype}"
        )
    expected = (raw / 255.0 - np.array(MEAN)) / np.array(STD)  # (N, H, W, C), float64
    for n, h, w, c in [(0, 0, 1, 0), (0, 2, 3, 1), (1, 4, 6, 2), (1, 0, 0, 2)]:
        got = out[n, c, h, w].item()
        if abs(got - expected[n, h, w, c]) > 1e-5:
            fail(
                f"out[{n}, {c}, {h}, {w}] : attendu {expected[n, h, w, c]:.5f} (le pixel "
                f"images[{n}, {h}, {w}, {c}] normalisé), obtenu {got:.5f}"
            )
    if not torch.allclose(out, torch.from_numpy(expected.transpose(0, 3, 1, 2)).float(), atol=1e-5):
        fail("out : attendu chaque pixel normalisé à sa place, obtenu des pixels déplacés")


def test_one_channel_is_the_original_picture_and_memory_is_contiguous(kata):
    convert = kata("camera_bug").to_model_input
    raw = images(n=1, h=6, w=4, seed=1)
    out = convert(raw, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    green = (out[0, 1] * 255).round().to(torch.uint8).numpy()
    if green.shape != (6, 4) or not np.array_equal(green, raw[0, :, :, 1]):
        fail(
            "canal vert de l'image convertie : attendu l'image verte d'origine (6 × 4), "
            "obtenu une autre image"
        )
    if not out.is_contiguous():
        fail("out.is_contiguous() : attendu True, obtenu False")
