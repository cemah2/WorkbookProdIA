"""Tests of P07.8 (modules/P07_pytorch_capot/katas/silu_function.py): a custom Function.

Oracles: torch.nn.functional.silu (values and autograd gradient), torch.autograd.gradcheck."""

import pytest
import torch
import torch.nn.functional as F


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def test_forward_matches_pytorch(kata):
    silu = kata("silu_function").silu
    x = torch.linspace(-6, 6, 25)
    got, expected = silu(x), F.silu(x)
    if got.shape != expected.shape or got.dtype != expected.dtype:
        fail(
            f"silu : attendu forme {tuple(expected.shape)} et {expected.dtype}, obtenu "
            f"{tuple(got.shape)} et {got.dtype}"
        )
    if not torch.allclose(got, expected, atol=1e-6):
        fail(f"silu(x) : attendu {expected[:4].tolist()}…, obtenu {got[:4].tolist()}…")


def test_backward_matches_autograd(kata):
    silu = kata("silu_function").silu
    x = torch.linspace(-6, 6, 25, dtype=torch.float64, requires_grad=True)
    upstream = torch.linspace(0.5, 2.0, 25, dtype=torch.float64)
    (silu(x) * upstream).sum().backward()
    mine = x.grad.clone()
    x.grad = None
    (F.silu(x) * upstream).sum().backward()
    if not torch.allclose(mine, x.grad, atol=1e-10):
        index = int((mine - x.grad).abs().argmax())
        fail(
            f"gradient de silu en x={x[index].item():.2f} : attendu {x.grad[index].item():.6f}, "
            f"obtenu {mine[index].item():.6f} (le gradient d'entrée est-il multiplié par "
            "grad_output ?)"
        )


def test_custom_function_is_really_used(kata):
    m = kata("silu_function")
    out = m.silu(torch.ones(3, requires_grad=True))
    name = type(out.grad_fn).__name__ if out.grad_fn is not None else None
    if name != "SiLUFunctionBackward":
        fail(f"nœud du graphe créé par silu : attendu SiLUFunctionBackward, obtenu {name}")


def test_only_the_input_is_saved(kata):
    silu = kata("silu_function").silu
    x = torch.randn(4, 5, requires_grad=True)
    out = silu(x)  # keep the output alive: its graph node holds the saved tensors
    saved = out.grad_fn.saved_tensors
    if len(saved) != 1 or saved[0] is not x:
        fail(
            f"tenseurs gardés pour la passe arrière : attendu 1 (l'entrée x), obtenu "
            f"{len(saved)}{' (pas x lui-même)' if len(saved) == 1 else ''}"
        )


def test_gradcheck_accepts_silu(kata):
    silu = kata("silu_function").silu
    x = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    if not torch.autograd.gradcheck(silu, (x,), eps=1e-6, atol=1e-4, raise_exception=False):
        fail("gradcheck(silu) : attendu True, obtenu False")


class _WrongBackward(torch.autograd.Function):
    """x ** 2 whose backward forgets the factor 2."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x**2

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return grad_output * x


def test_check_gradient_tells_right_from_wrong(kata):
    m = kata("silu_function")
    if m.check_gradient(m.silu, (3, 4)) is not True:
        fail("check_gradient(silu, (3, 4)) : attendu True, obtenu autre chose")
    got = m.check_gradient(_WrongBackward.apply, (5,))
    if got is not False:
        fail(
            f"check_gradient d'un backward faux (x² dont le gradient oublie le 2) : attendu "
            f"False, obtenu {got!r} (gradcheck doit renvoyer False sans lever d'exception)"
        )


def test_check_gradient_uses_float64_and_the_seed(kata):
    m = kata("silu_function")
    seen = []

    def spy(x):
        seen.append((x.dtype, tuple(x.shape), x.requires_grad, x.detach().clone()))
        return x * 3

    m.check_gradient(spy, (2, 3), seed=7)
    if not seen:
        fail("check_gradient n'a jamais appelé fn")
    dtype, shape, requires_grad, values = seen[0]
    if (dtype, shape, requires_grad) != (torch.float64, (2, 3), True):
        fail(
            f"entrée donnée à fn : attendu (torch.float64, (2, 3), requires_grad=True), "
            f"obtenu ({dtype}, {shape}, requires_grad={requires_grad})"
        )
    expected = torch.randn(2, 3, generator=torch.Generator().manual_seed(7), dtype=torch.float64)
    if not torch.equal(values, expected):
        fail(
            "entrée donnée à fn : attendu le tirage de torch.Generator().manual_seed(seed), "
            "obtenu d'autres valeurs"
        )
