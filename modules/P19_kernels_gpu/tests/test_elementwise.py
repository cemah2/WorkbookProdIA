"""Tests of P19.5 (element-wise kernels), katas/elementwise.py.

Oracles: ``x + y`` and ``F.gelu(x + bias, approximate="tanh")`` of PyTorch. Without a GPU, the
kernels run in Triton's interpreter (a few seconds for the whole file)."""

import math

import pytest
import torch
import torch.nn.functional as F

# The interpreter computes with NumPy, which warns about harmless things (an exp that
# overflows to inf inside a sigmoid, which then gives 0 as it should).
pytestmark = pytest.mark.filterwarnings(
    "ignore::RuntimeWarning:triton.runtime.interpreter",
    "ignore::DeprecationWarning:triton.runtime.interpreter",
)


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def worst(got: torch.Tensor, want: torch.Tensor) -> tuple[float, int]:
    """Largest absolute gap and its flat index (NaN counts as an infinite gap)."""
    gap = (got.double() - want.double()).abs().flatten()
    gap = torch.where(torch.isnan(gap), torch.full_like(gap, math.inf), gap)
    index = int(gap.argmax())
    return float(gap[index]), index


def padded(values: torch.Tensor, pad: int, fill: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(view, buffer): ``view`` holds ``values`` and is followed in memory by ``pad`` x ``fill``."""
    buffer = torch.full((values.numel() + pad,), fill, dtype=values.dtype, device=values.device)
    view = buffer[: values.numel()]
    view.copy_(values.flatten())
    return view, buffer


# ---------------------------------------------------------------- add


@pytest.mark.parametrize(
    ("n", "block"), [(1, 16), (7, 16), (1000, 256), (4096, 1024), (5000, 1024)]
)
def test_add_matches_torch(kata, device, n, block):
    torch.manual_seed(n)
    x = torch.randn(n, device=device)
    y = torch.randn(n, device=device)
    got = kata("elementwise").add(x, y, block_size=block)
    if got.shape != x.shape or got.dtype != x.dtype:
        fail(
            f"add(x, y) pour n = {n} : attendu un tenseur de forme {tuple(x.shape)} en "
            f"{x.dtype}, obtenu {tuple(got.shape)} en {got.dtype}"
        )
    gap, index = worst(got, x + y)
    if gap > 0:
        fail(
            f"add(x, y) pour n = {n}, block_size = {block} : attendu x + y exactement, obtenu un "
            f"écart de {gap:.3g} à l'indice {index} (sur {n} ; un bloc compte {block} éléments)"
        )


def test_add_keeps_shape_and_dtype(kata, device):
    x = torch.randn(3, 5, 7, device=device).half()
    y = torch.randn(3, 5, 7, device=device).half()
    got = kata("elementwise").add(x, y, block_size=64)
    if got.shape != x.shape or got.dtype != torch.float16:
        fail(
            f"add de deux tenseurs (3, 5, 7) en float16 : attendu la forme (3, 5, 7) en "
            f"float16, obtenu {tuple(got.shape)} en {got.dtype}"
        )
    gap, index = worst(got, x + y)
    if gap > 0:
        fail(
            f"add en float16 : attendu x + y exactement, obtenu un écart de {gap:.3g} (indice "
            f"{index})"
        )


def test_add_empty(kata, device):
    x = torch.empty(0, device=device)
    got = kata("elementwise").add(x, x.clone())
    if got.shape != (0,):
        fail(
            "add de deux tenseurs vides : attendu un tenseur vide, obtenu la forme "
            f"{tuple(got.shape)}"
        )


def test_add_kernel_stays_inside(kata, device):
    """The kernel itself, launched on views followed by other data in memory."""
    m = kata("elementwise")
    n, block = 300, 128  # 3 programs; the last one sticks out by 84 elements
    torch.manual_seed(0)
    x, _ = padded(torch.randn(n, device=device), 100, math.nan)
    y, _ = padded(torch.randn(n, device=device), 100, math.nan)
    out, out_buffer = padded(torch.zeros(n, device=device), 100, -7.0)
    m.add_kernel[(3,)](x, y, out, n, BLOCK_SIZE=block)
    touched = int((out_buffer[n:] != -7.0).sum())
    if touched:
        fail(
            f"add_kernel avec n = {n}, BLOCK_SIZE = {block}, 3 programmes : attendu aucune "
            f"écriture après les {n} éléments de out, obtenu {touched} valeurs écrasées juste "
            f"après (en mémoire, elles appartiennent à quelqu'un d'autre)"
        )
    gap, index = worst(out, x + y)
    if gap > 0:
        fail(f"add_kernel : attendu out = x + y, obtenu un écart de {gap:.3g} à l'indice {index}")


@pytest.mark.parametrize(
    ("make", "what"),
    [
        (lambda d: (torch.ones(4, device=d), torch.ones(5, device=d), 16), "formes (4,) et (5,)"),
        (
            lambda d: (torch.ones(4, device=d), torch.ones(4, device=d).double(), 16),
            "float32 et float64",
        ),
        (
            lambda d: (torch.ones(4, 3, device=d).t(), torch.ones(3, 4, device=d), 16),
            "x transposé (non contigu)",
        ),
        (lambda d: (torch.ones(4, device=d), torch.ones(4, device=d), 100), "block_size = 100"),
    ],
    ids=["shapes", "dtypes", "transposed", "block100"],
)
def test_add_rejects(kata, device, expect_error, make, what):
    x, y, block = make(device)
    m = kata("elementwise")
    expect_error(ValueError, lambda: m.add(x, y, block_size=block), f"add avec {what}")


# ---------------------------------------------------------------- bias + GELU


@pytest.mark.parametrize(
    ("shape", "block"), [((1, 5), 16), ((37, 129), 128), ((4, 8, 100), 256), ((64, 1000), 1024)]
)
def test_bias_gelu_matches_torch(kata, device, shape, block):
    torch.manual_seed(sum(shape))
    x = 3 * torch.randn(shape, device=device)
    bias = torch.randn(shape[-1], device=device)
    got = kata("elementwise").bias_gelu(x, bias, block_size=block)
    want = F.gelu(x + bias, approximate="tanh")
    if got.shape != x.shape or got.dtype != x.dtype:
        fail(
            f"bias_gelu pour x de forme {shape} : attendu la forme {shape} en {x.dtype}, obtenu "
            f"{tuple(got.shape)} en {got.dtype}"
        )
    gap, index = worst(got, want)
    if gap > 1e-5:
        row, col = divmod(index, shape[-1])
        fail(
            f"bias_gelu pour x de forme {shape}, block_size = {block} : attendu "
            f"F.gelu(x + bias, approximate='tanh') à 1e-5 près, obtenu un écart de {gap:.3g} "
            f"(élément {index} à plat : ligne {row}, colonne {col}, qui reçoit bias[{col}])"
        )


def test_bias_gelu_float16(kata, device):
    torch.manual_seed(1)
    x = (3 * torch.randn(16, 300, device=device)).half()
    bias = torch.randn(300, device=device).half()
    got = kata("elementwise").bias_gelu(x, bias, block_size=512)
    want = F.gelu(x.float() + bias.float(), approximate="tanh")
    if got.dtype != torch.float16:
        fail(f"bias_gelu en float16 : attendu un résultat en float16, obtenu {got.dtype}")
    gap, _ = worst(got.float(), want)
    if gap > 1e-2:
        fail(
            f"bias_gelu en float16 : attendu le calcul en float32 arrondi en float16 (écart "
            f"≤ 1e-2 pour des valeurs jusqu'à 12), obtenu un écart de {gap:.3g}"
        )


def test_bias_gelu_kernel_stays_inside(kata, device):
    m = kata("elementwise")
    rows, cols, block = 3, 50, 64  # 150 elements, 3 programs; the last one sticks out by 42
    torch.manual_seed(2)
    x, _ = padded(torch.randn(rows * cols, device=device), 64, math.nan)
    bias = torch.randn(cols, device=device)
    out, out_buffer = padded(torch.zeros(rows * cols, device=device), 64, -7.0)
    m.bias_gelu_kernel[(3,)](x, bias, out, rows * cols, cols, BLOCK_SIZE=block)
    touched = int((out_buffer[rows * cols :] != -7.0).sum())
    if touched:
        fail(
            f"bias_gelu_kernel sur 150 éléments, BLOCK_SIZE = {block} : attendu aucune écriture "
            f"après les 150 éléments de out, obtenu {touched} valeurs écrasées"
        )
    want = F.gelu(x.view(rows, cols) + bias, approximate="tanh").flatten()
    gap, index = worst(out, want)
    if gap > 1e-5:
        fail(
            f"bias_gelu_kernel : attendu GELU(x + bias), obtenu un écart de {gap:.3g} à l'indice "
            f"{index}"
        )


@pytest.mark.parametrize(
    ("make", "what"),
    [
        (
            lambda d: (torch.ones(4, 5, device=d), torch.ones(4, device=d)),
            "bias de forme (4,) pour x (4, 5)",
        ),
        (
            lambda d: (torch.ones(4, 5, device=d), torch.ones(1, 5, device=d)),
            "bias de forme (1, 5)",
        ),
        (
            lambda d: (torch.ones(4, 5, device=d), torch.ones(5, device=d).half()),
            "float32 et float16",
        ),
        (
            lambda d: (torch.ones(5, 4, device=d).t(), torch.ones(5, device=d)),
            "x transposé (non contigu)",
        ),
    ],
    ids=["bias_n", "bias_2d", "dtypes", "transposed"],
)
def test_bias_gelu_rejects(kata, device, expect_error, make, what):
    x, bias = make(device)
    m = kata("elementwise")
    expect_error(ValueError, lambda: m.bias_gelu(x, bias), f"bias_gelu avec {what}")
