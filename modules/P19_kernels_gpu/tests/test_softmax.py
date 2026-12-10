"""Tests of P19.6 (fused softmax), katas/softmax.py.

Oracle: ``torch.softmax(x, dim=-1)`` of PyTorch. Without a GPU, the kernels run in Triton's
interpreter."""

import math

import pytest
import torch

# The interpreter computes with NumPy, which warns about harmless things (an exp that
# overflows to inf inside a sigmoid, which then gives 0 as it should).
pytestmark = pytest.mark.filterwarnings(
    "ignore::RuntimeWarning:triton.runtime.interpreter",
    "ignore::DeprecationWarning:triton.runtime.interpreter",
)


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def worst(got: torch.Tensor, want: torch.Tensor) -> tuple[float, int, int]:
    """Largest absolute gap, with its row and column (NaN counts as an infinite gap)."""
    gap = (got.double() - want.double()).abs()
    gap = torch.where(torch.isnan(gap), torch.full_like(gap, math.inf), gap)
    index = int(gap.argmax())
    row, col = divmod(index, gap.shape[1])
    return float(gap[row, col]), row, col


def check(got: torch.Tensor, x: torch.Tensor, call: str, tol: float = 1e-6) -> None:
    if got.shape != x.shape or got.dtype != x.dtype:
        fail(
            f"{call} : attendu la forme {tuple(x.shape)} en {x.dtype}, obtenu "
            f"{tuple(got.shape)} en {got.dtype}"
        )
    want = torch.softmax(x.float(), dim=-1)
    gap, row, col = worst(got.float(), want)
    if gap > tol:
        fail(
            f"{call} : attendu torch.softmax(x, -1) à {tol:g} près, obtenu un écart de {gap:.3g} "
            f"(ligne {row}, colonne {col} ; la ligne compte {x.shape[1]} colonnes)"
        )


# ---------------------------------------------------------------- softmax, one row per program


@pytest.mark.parametrize("shape", [(1, 1), (3, 7), (33, 300), (8, 1024), (5, 1025)])
def test_softmax_matches_torch(kata, device, shape):
    torch.manual_seed(shape[1])
    x = torch.randn(shape, device=device)
    check(kata("softmax").softmax(x), x, f"softmax(x) pour x de forme {shape}")


def test_softmax_large_values(kata, device):
    torch.manual_seed(3)
    x = 200 * torch.randn(6, 100, device=device)  # exp(200) overflows float32
    got = kata("softmax").softmax(x)
    if not torch.isfinite(got).all():
        fail(
            "softmax de valeurs jusqu'à ±600 : attendu des valeurs finies (le softmax stable), "
            f"obtenu {int((~torch.isfinite(got)).sum())} valeurs inf ou nan"
        )
    check(got, x, "softmax de valeurs jusqu'à ±600")


def test_softmax_spaced_rows(kata, device):
    """x = y[:, :300]: rows of 300 values, 500 apart in memory; the 200 after each row differ."""
    torch.manual_seed(4)
    y = torch.randn(9, 500, device=device)
    y[:, 300:] = 50.0
    x = y[:, :300]
    check(kata("softmax").softmax(x), x, "softmax(y[:, :300]) (lignes espacées de 500 valeurs)")


def test_softmax_padding_counts_for_nothing(kata, device):
    """300 columns in a block of 512: the 212 extra places must weigh nothing in the sum."""
    x = torch.zeros(2, 300, device=device)
    got = kata("softmax").softmax(x)
    total = float(got.double().sum(dim=1).max())
    if abs(float(got[0, 0]) - 1 / 300) > 1e-6:
        fail(
            f"softmax d'une ligne de 300 zéros : attendu 1/300 = {1 / 300:.6f} partout, obtenu "
            f"{float(got[0, 0]):.6f} en colonne 0 (somme d'une ligne : {total:.4f})"
        )


def test_softmax_float16(kata, device):
    torch.manual_seed(5)
    x = (4 * torch.randn(7, 333, device=device)).half()
    check(kata("softmax").softmax(x), x, "softmax en float16", tol=1e-3)


def test_softmax_kernel_stays_inside(kata, device):
    """The kernel itself, writing into a view whose rows are followed by other data."""
    m = kata("softmax")
    rows, cols, block = 4, 40, 64
    torch.manual_seed(6)
    x = torch.randn(rows, cols, device=device)
    out_buffer = torch.full((rows, cols + 30), -7.0, device=device)
    out = out_buffer[:, :cols]
    m.softmax_kernel[(rows,)](out, x, x.stride(0), out.stride(0), cols, BLOCK_SIZE=block)
    touched = int((out_buffer[:, cols:] != -7.0).sum())
    if touched:
        fail(
            f"softmax_kernel, lignes de {cols} valeurs, BLOCK_SIZE = {block} : attendu aucune "
            f"écriture après la colonne {cols - 1} de out, obtenu {touched} valeurs écrasées"
        )
    gap, row, col = worst(out, torch.softmax(x, dim=-1))
    if gap > 1e-6:
        fail(
            f"softmax_kernel : attendu le softmax de chaque ligne, obtenu un écart de {gap:.3g} "
            f"(ligne {row}, colonne {col})"
        )


def test_softmax_empty(kata, device):
    m = kata("softmax")
    for shape in [(0, 5), (3, 0)]:
        got = m.softmax(torch.empty(shape, device=device))
        if got.shape != shape:
            fail(
                f"softmax d'un tenseur vide {shape} : attendu la forme {shape}, obtenu "
                f"{tuple(got.shape)}"
            )


@pytest.mark.parametrize(
    ("make", "what"),
    [
        (lambda d: torch.ones(5, device=d), "x à une dimension"),
        (lambda d: torch.ones(2, 3, 4, device=d), "x à trois dimensions"),
        (lambda d: torch.ones(6, 4, device=d).t(), "x transposé (colonnes non contiguës)"),
        (lambda d: torch.ones(1, 65537, device=d), "65 537 colonnes (plus que MAX_FUSED_COLS)"),
    ],
    ids=["1d", "3d", "transposed", "too_wide"],
)
def test_softmax_rejects(kata, device, expect_error, make, what):
    x = make(device)
    m = kata("softmax")
    expect_error(ValueError, lambda: m.softmax(x), f"softmax avec {what}")


# ---------------------------------------------------------------- online softmax, tile by tile


@pytest.mark.parametrize(
    ("shape", "block"), [((3, 7), 16), ((5, 300), 64), ((4, 1000), 128), ((2, 70000), 8192)]
)
def test_online_softmax_matches_torch(kata, device, shape, block):
    torch.manual_seed(shape[1])
    x = 3 * torch.randn(shape, device=device)
    got = kata("softmax").online_softmax(x, block_size=block)
    check(got, x, f"online_softmax(x, block_size = {block}) pour x de forme {shape}")


def test_online_softmax_rising_maximum(kata, device):
    """Each tile holds larger values than the one before: the running sum must be rescaled."""
    x = torch.arange(256, dtype=torch.float32, device=device).repeat(2, 1) / 8
    x[1] = x[1].flip(0)  # the second row: the maximum is in the first tile
    got = kata("softmax").online_softmax(x, block_size=32)
    check(got, x, "online_softmax d'une ligne croissante (0 à 31,9), tuiles de 32 valeurs")


def test_online_softmax_large_values(kata, device):
    torch.manual_seed(7)
    x = 200 * torch.randn(3, 500, device=device)
    got = kata("softmax").online_softmax(x, block_size=64)
    if not torch.isfinite(got).all():
        fail(
            "online_softmax de valeurs jusqu'à ±600 : attendu des valeurs finies, obtenu "
            f"{int((~torch.isfinite(got)).sum())} valeurs inf ou nan"
        )
    check(got, x, "online_softmax de valeurs jusqu'à ±600")


def test_online_softmax_spaced_rows_float16(kata, device):
    torch.manual_seed(8)
    y = (3 * torch.randn(4, 700, device=device)).half()
    y[:, 450:] = 40.0
    x = y[:, :450]
    check(
        kata("softmax").online_softmax(x, block_size=128),
        x,
        "online_softmax(y[:, :450]) en float16",
        tol=1e-3,
    )


def test_online_softmax_rejects_block(kata, device, expect_error):
    x = torch.ones(2, 10, device=device)
    m = kata("softmax")
    expect_error(
        ValueError,
        lambda: m.online_softmax(x, block_size=48),
        "online_softmax avec block_size = 48",
    )
    expect_error(
        ValueError, lambda: m.online_softmax(x.t(), block_size=16), "online_softmax de x transposé"
    )
    expect_error(
        ValueError,
        lambda: m.online_softmax(x[0], block_size=16),
        "online_softmax d'un x à une dimension",
    )


def test_online_softmax_kernel_stays_inside(kata, device):
    """The kernel itself, writing into a view whose rows are followed by other data."""
    m = kata("softmax")
    rows, cols, block = 3, 100, 32  # 4 tiles per row, the last one sticks out by 28
    torch.manual_seed(13)
    x = torch.randn(rows, cols, device=device)
    out_buffer = torch.full((rows + 1, cols + 40), -7.0, device=device)
    out = out_buffer[:rows, :cols]
    m.online_softmax_kernel[(rows,)](out, x, x.stride(0), out.stride(0), cols, BLOCK_SIZE=block)
    outside = torch.ones_like(out_buffer, dtype=torch.bool)
    outside[:rows, :cols] = False
    touched = int((out_buffer[outside] != -7.0).sum())
    if touched:
        fail(
            f"online_softmax_kernel, lignes de {cols} valeurs, tuiles de {block} : attendu aucune "
            f"écriture après la colonne {cols - 1} de out, obtenu {touched} valeurs écrasées"
        )
    gap, row, col = worst(out, torch.softmax(x, dim=-1))
    if gap > 1e-6:
        fail(
            f"online_softmax_kernel : attendu le softmax de chaque ligne, obtenu un écart de "
            f"{gap:.3g} (ligne {row}, colonne {col})"
        )
