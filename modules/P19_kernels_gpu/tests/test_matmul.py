"""Tests of P19.7 (tiled matrix product), katas/matmul.py.

Oracles: ``a @ b`` of PyTorch, in float64 for the reference values; hand-computed traffic.
Without a GPU, the kernel runs in Triton's interpreter."""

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
    """Largest gap relative to the scale of the result, with its row and column."""
    scale = float(want.abs().max()) or 1.0
    gap = (got.double() - want.double()).abs() / scale
    gap = torch.where(torch.isnan(gap), torch.full_like(gap, math.inf), gap)
    index = int(gap.argmax())
    row, col = divmod(index, gap.shape[1])
    return float(gap[row, col]), row, col


def check(got, a, b, call: str, tol: float) -> None:
    m, n = a.shape[0], b.shape[1]
    if got.shape != (m, n) or got.dtype != a.dtype:
        fail(
            f"{call} : attendu la forme {(m, n)} en {a.dtype}, obtenu {tuple(got.shape)} en "
            f"{got.dtype}"
        )
    if got.numel() == 0:
        return
    want = a.double() @ b.double()
    gap, row, col = worst(got, want)
    if gap > tol:
        fail(
            f"{call} : attendu a @ b (écart relatif ≤ {tol:g}), obtenu un écart relatif de "
            f"{gap:.3g} en C[{row}, {col}]"
        )


# ---------------------------------------------------------------- the product


@pytest.mark.parametrize(
    ("m", "k", "n", "blocks"),
    [
        (70, 90, 50, (32, 32, 32)),
        (64, 64, 64, (32, 32, 32)),
        (33, 17, 65, (16, 16, 16)),
        (1, 1, 1, (16, 16, 16)),
        (40, 100, 24, (16, 32, 64)),
    ],
)
def test_matmul_matches_torch(kata, device, m, k, n, blocks):
    torch.manual_seed(m + k + n)
    a = torch.randn(m, k, device=device)
    b = torch.randn(k, n, device=device)
    bm, bn, bk = blocks
    got = kata("matmul").matmul(a, b, block_m=bm, block_n=bn, block_k=bk)
    check(got, a, b, f"matmul de ({m}, {k}) @ ({k}, {n}), tuiles {blocks}", tol=1e-4)


def test_matmul_float16(kata, device):
    torch.manual_seed(9)
    a = torch.randn(48, 80, device=device).half()
    b = torch.randn(80, 40, device=device).half()
    got = kata("matmul").matmul(a, b)
    check(got, a, b, "matmul en float16 (accumulé en float32)", tol=2e-3)


def test_matmul_strided_views(kata, device):
    """a.T and a slice: the kernel must use the strides it receives, without a copy."""
    torch.manual_seed(10)
    base = torch.randn(60, 45, device=device)
    other = torch.randn(80, 50, device=device)
    a = base.t()  # (45, 60), strides (1, 45)
    b = other[10:70, :30]  # (60, 30), strides (50, 1)
    got = kata("matmul").matmul(a, b)
    check(got, a, b, "matmul(base.t(), other[10:70, :30]) (vues non contiguës)", tol=1e-4)


def test_matmul_padding_counts_for_nothing(kata, device):
    """a and b are views followed by NaN in memory: what lies beyond K must never be read."""
    torch.manual_seed(11)
    a_buffer = torch.full((40, 64), math.nan, device=device)
    b_buffer = torch.full((64, 50), math.nan, device=device)
    a = a_buffer[:, :20]  # K = 20: the next 44 values of each row are NaN
    b = b_buffer[:20, :]  # the rows after row 19 are NaN
    a.copy_(torch.randn(40, 20, device=device))
    b.copy_(torch.randn(20, 50, device=device))
    got = kata("matmul").matmul(a, b, block_m=16, block_n=16, block_k=32)
    check(got, a, b, "matmul avec K = 20 et block_k = 32 (NaN juste après les matrices)", tol=1e-4)


def test_matmul_kernel_stays_inside(kata, device):
    m_, n_, k_ = 20, 24, 16
    torch.manual_seed(12)
    a = torch.randn(m_, k_, device=device)
    b = torch.randn(k_, n_, device=device)
    c_buffer = torch.full((m_ + 13, n_ + 9), -7.0, device=device)
    c = c_buffer[:m_, :n_]
    kata("matmul").matmul_kernel[(2, 2)](
        a,
        b,
        c,
        m_,
        n_,
        k_,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        BLOCK_M=16,
        BLOCK_N=16,
        BLOCK_K=16,
    )
    outside = torch.ones_like(c_buffer, dtype=torch.bool)
    outside[:m_, :n_] = False
    touched = int((c_buffer[outside] != -7.0).sum())
    if touched:
        fail(
            f"matmul_kernel pour C ({m_}, {n_}) en tuiles 16 x 16 (grille 2 x 2) : attendu "
            f"aucune écriture hors de C, obtenu {touched} valeurs écrasées autour"
        )
    check(c, a, b, "matmul_kernel sur une vue de C", tol=1e-4)


def test_matmul_degenerate(kata, device):
    m = kata("matmul")
    got = m.matmul(torch.ones(3, 0, device=device), torch.ones(0, 4, device=device))
    if got.shape != (3, 4) or bool((got != 0).any()):
        fail(
            "matmul de (3, 0) @ (0, 4) : attendu une matrice (3, 4) de zéros, obtenu "
            f"{got.tolist()}"
        )
    got = m.matmul(torch.ones(0, 5, device=device), torch.ones(5, 4, device=device))
    if got.shape != (0, 4):
        fail(f"matmul de (0, 5) @ (5, 4) : attendu la forme (0, 4), obtenu {tuple(got.shape)}")


@pytest.mark.parametrize(
    ("make", "what", "blocks"),
    [
        (lambda d: (torch.ones(3, 4, device=d), torch.ones(5, 2, device=d)), "(3, 4) @ (5, 2)", {}),
        (lambda d: (torch.ones(4, device=d), torch.ones(4, 2, device=d)), "a à une dimension", {}),
        (
            lambda d: (torch.ones(3, 4, device=d), torch.ones(4, 2, device=d).half()),
            "float32 @ float16",
            {},
        ),
        (
            lambda d: (torch.ones(3, 4, device=d), torch.ones(4, 2, device=d)),
            "block_m = 24",
            {"block_m": 24},
        ),
        (
            lambda d: (torch.ones(3, 4, device=d), torch.ones(4, 2, device=d)),
            "block_k = 8",
            {"block_k": 8},
        ),
    ],
    ids=["shapes", "1d", "dtypes", "block_m24", "block_k8"],
)
def test_matmul_rejects(kata, device, expect_error, make, what, blocks):
    a, b = make(device)
    m = kata("matmul")
    expect_error(ValueError, lambda: m.matmul(a, b, **blocks), f"matmul avec {what}")


# ---------------------------------------------------------------- memory traffic


@pytest.mark.parametrize(
    ("args", "want_bytes"),
    [
        ((1024, 1024, 1024, 64, 64), 4 * 33 * 1024 * 1024),
        ((100, 50, 10, 32, 32), 4 * (2 * 100 * 10 + 4 * 10 * 50 + 100 * 50)),
        ((128, 256, 64, 128, 256), 4 * (128 * 64 + 64 * 256 + 128 * 256)),
        ((10, 10, 10, 1, 1), 4 * (1000 + 1000 + 100)),
    ],
)
def test_tiled_traffic(kata, args, want_bytes):
    m, n, k, bm, bn = args
    got_bytes, got_intensity = kata("matmul").tiled_traffic(m, n, k, bm, bn)
    if got_bytes != want_bytes:
        fail(
            f"tiled_traffic(M={m}, N={n}, K={k}, block_m={bm}, block_n={bn}) : attendu "
            f"{want_bytes} octets, obtenu {got_bytes}"
        )
    want_intensity = 2 * m * n * k / want_bytes
    if abs(got_intensity - want_intensity) > 1e-9 * want_intensity:
        fail(
            f"tiled_traffic(M={m}, N={n}, K={k}, …) : attendu une intensité de "
            f"{want_intensity:.4f} FLOP/octet, obtenu {got_intensity:.4f}"
        )


def test_tiled_traffic_half_precision(kata):
    got, _ = kata("matmul").tiled_traffic(256, 256, 256, 64, 64, bytes_per_element=2)
    want = 2 * (4 * 256 * 256 + 4 * 256 * 256 + 256 * 256)
    if got != want:
        fail(
            f"tiled_traffic(256, 256, 256, 64, 64, bytes_per_element=2) : attendu {want} octets, "
            f"obtenu {got}"
        )


def test_tiled_traffic_rejects(kata, expect_error):
    m = kata("matmul")
    expect_error(ValueError, lambda: m.tiled_traffic(0, 4, 4, 2, 2), "tiled_traffic avec M = 0")
    expect_error(
        ValueError, lambda: m.tiled_traffic(4, 4, 4, 2, 0), "tiled_traffic avec block_n = 0"
    )
