"""Tests of the kata P14.6: box_downscale in katas/preprocess.hpp (C++), compared with NumPy.

The tests compile tests/preprocess_bindings.cpp, which includes YOUR header, into a Python
module (a few seconds the first time). A compiler error is shown as the test failure.
"""

import numpy as np
import pytest


@pytest.fixture
def prep(cpp_kata):
    return cpp_kata("preprocess.hpp", "P14.6", bindings="preprocess_bindings.cpp")


def numpy_box(frame: np.ndarray, factor: int) -> np.ndarray:
    """Oracle: mean of each factor x factor block, halves rounded up, as (3, H/f, W/f)."""
    height, width, _ = frame.shape
    blocks = frame.reshape(height // factor, factor, width // factor, factor, 3)
    sums = blocks.sum(axis=(1, 3), dtype=np.int64)
    area = factor * factor
    return ((sums + area // 2) // area).astype(np.uint8).transpose(2, 0, 1)


def run(prep, frame: np.ndarray, factor: int) -> np.ndarray:
    height, width, _ = frame.shape
    out = prep.box_downscale(frame, height, width, factor)
    expected = 3 * (height // factor) * (width // factor)
    assert out.size == expected, (
        f"attendu {expected} valeurs (3 × {height // factor} × {width // factor}), "
        f"obtenu {out.size}"
    )
    return out.reshape(3, height // factor, width // factor)


def first_difference(got: np.ndarray, expected: np.ndarray) -> str:
    c, y, x = np.argwhere(got != expected)[0]
    return (
        f"{int((got != expected).sum())} valeur(s) différente(s) ; la première au canal {c}, "
        f"ligne {y}, colonne {x} : attendu {expected[c, y, x]}, obtenu {got[c, y, x]}"
    )


def test_factor_one_only_reorders_the_channels(prep):
    frame = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    got = run(prep, frame, 1)
    expected = frame.transpose(2, 0, 1)
    assert np.array_equal(got, expected), (
        "facteur 1 : attendu l'image en plans (tous les R, puis les G, puis les B), "
        + first_difference(got, expected)
    )


def test_each_channel_keeps_its_own_values(prep):
    frame = np.empty((8, 12, 3), dtype=np.uint8)
    frame[..., 0], frame[..., 1], frame[..., 2] = 10, 20, 30
    got = run(prep, frame, 2)
    means = [int(got[c].mean()) for c in range(3)]
    assert means == [10, 20, 30], f"attendu les plans R, G, B à 10, 20, 30, obtenu {means}"


@pytest.mark.parametrize(
    ("height", "width", "factor"),
    [(8, 12, 2), (9, 12, 3), (16, 8, 4), (384, 512, 4)],
    ids=["8x12-f2", "9x12-f3", "16x8-f4", "384x512-f4"],
)
def test_matches_numpy_on_random_frames(prep, height, width, factor):
    frame = np.random.default_rng(height + width).integers(0, 256, (height, width, 3), np.uint8)
    got = run(prep, frame, factor)
    expected = numpy_box(frame, factor)
    assert np.array_equal(got, expected), (
        f"image {height} × {width}, facteur {factor} : " + first_difference(got, expected)
    )


def test_rounds_halves_up(prep):
    # Four 2 x 2 blocks whose means are 0.5, 1.25, 1.75 and 2.5 (the same in every channel).
    blocks = [[0, 1, 0, 1], [1, 1, 1, 2], [2, 2, 2, 1], [2, 3, 2, 3]]
    frame = np.zeros((2, 8, 3), dtype=np.uint8)
    for b, (v00, v01, v10, v11) in enumerate(blocks):
        frame[0, 2 * b], frame[0, 2 * b + 1] = v00, v01
        frame[1, 2 * b], frame[1, 2 * b + 1] = v10, v11
    got = run(prep, frame, 2)[0, 0].tolist()
    assert got == [1, 1, 2, 3], (
        f"moyennes 0.5, 1.25, 1.75, 2.5 : attendu [1, 1, 2, 3] (moitiés vers le haut), obtenu {got}"
    )


def test_white_stays_white(prep):
    frame = np.full((384, 512, 3), 255, dtype=np.uint8)
    got = run(prep, frame, 4)
    assert got.min() == 255, (
        f"image blanche : attendu 255 partout, obtenu un minimum de {got.min()} "
        "(une somme de 16 valeurs de 255 tient-elle dans ton type ?)"
    )


@pytest.mark.parametrize(
    ("height", "width", "factor", "size", "case"),
    [
        (8, 12, 0, 8 * 12 * 3, "facteur 0"),
        (8, 12, -2, 8 * 12 * 3, "facteur négatif"),
        (9, 12, 2, 9 * 12 * 3, "hauteur 9 avec un facteur 2"),
        (8, 10, 4, 8 * 10 * 3, "largeur 10 avec un facteur 4"),
        (0, 12, 2, 0, "hauteur 0"),
        (8, 0, 2, 0, "largeur 0"),
        (8, 12, 2, 8 * 12 * 3 - 1, "un octet de moins que height × width × 3"),
        (8, 12, 2, 8 * 12 * 3 + 1, "un octet de plus que height × width × 3"),
    ],
    ids=[
        "factor-0",
        "factor-negative",
        "height-9",
        "width-10",
        "height-0",
        "width-0",
        "one-byte-short",
        "one-byte-extra",
    ],
)
def test_rejects_bad_arguments(prep, expect_error, height, width, factor, size, case):
    frame = np.zeros(size, dtype=np.uint8)
    expect_error(
        ValueError,
        lambda: prep.box_downscale(frame, height, width, factor),
        f"box_downscale avec {case} (std::invalid_argument devient ValueError)",
    )
