"""Tests of P07.12 (modules/P07_pytorch_capot/katas/straight_through.py): straight-through.

Oracles: torch.round (values) and torch.fake_quantize_per_tensor_affine (values, gradient)."""

import pytest
import torch


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def grad_of(fn, x):
    x = x.clone().requires_grad_(True)
    out = fn(x)
    (out * torch.arange(1.0, x.numel() + 1).view_as(x)).sum().backward()
    return out.detach(), x.grad


@pytest.mark.parametrize("name", ["round_ste", "round_ste_detach"])
def test_value_is_round_gradient_is_identity(kata, name):
    fn = getattr(kata("straight_through"), name)
    x = torch.tensor([0.4, 1.6, -2.5, 2.5, 3.0, -0.7])
    value, grad = grad_of(fn, x)
    if not torch.equal(value, torch.round(x)):
        fail(f"{name}(x) : attendu {torch.round(x).tolist()}, obtenu {value.tolist()}")
    weights = torch.arange(1.0, 7.0)
    if grad is None or not torch.equal(grad, weights):
        fail(
            f"gradient de {name} : attendu le gradient amont inchangé {weights.tolist()}, "
            f"obtenu {None if grad is None else grad.tolist()}"
        )


def test_round_ste_uses_the_function(kata):
    m = kata("straight_through")
    out = m.round_ste(torch.ones(2, requires_grad=True))
    name = type(out.grad_fn).__name__ if out.grad_fn is not None else None
    if name != "RoundSTEBackward":
        fail(f"nœud créé par round_ste : attendu RoundSTEBackward, obtenu {name}")


def test_fake_quantize_matches_pytorch(kata):
    fq = kata("straight_through").fake_quantize
    torch.manual_seed(0)
    x = torch.randn(200) * 8  # some values beyond the int8 range at scale 0.05
    for scale, zp, qmin, qmax in [(0.05, 0, -128, 127), (0.1, 10, 0, 255), (0.5, -3, -8, 7)]:
        got, got_grad = grad_of(lambda t, s=scale, z=zp, a=qmin, b=qmax: fq(t, s, z, a, b), x)
        exp, exp_grad = grad_of(
            lambda t, s=scale, z=zp, a=qmin, b=qmax: torch.fake_quantize_per_tensor_affine(
                t, s, z, a, b
            ),
            x,
        )
        if not torch.allclose(got, exp, atol=1e-5):
            i = int((got - exp).abs().argmax())
            fail(
                f"fake_quantize(x={x[i].item():.4f}, scale={scale}, zero_point={zp}, "
                f"[{qmin}, {qmax}]) : attendu {exp[i].item():.4f}, obtenu {got[i].item():.4f}"
            )
        # x / scale * scale is not exactly x in floating point: compare with a tolerance
        if got_grad is None or not torch.allclose(got_grad, exp_grad, rtol=1e-4):
            i = 0 if got_grad is None else int((got_grad - exp_grad).abs().argmax())
            fail(
                f"gradient de fake_quantize en x={x[i].item():.4f} (scale={scale}, [{qmin}, "
                f"{qmax}]) : attendu {exp_grad[i].item():.1f}, obtenu "
                f"{'rien' if got_grad is None else round(got_grad[i].item(), 1)} (le gradient "
                "amont vaut ici l'indice de l'élément ; 0 attendu si x sature)"
            )


def test_fake_quantize_error_and_saturation(kata):
    fq = kata("straight_through").fake_quantize
    x = torch.linspace(-6, 6, 241)
    out = fq(x, 0.05)
    inside = (x >= -6.4) & (x <= 6.35)
    if (out[inside] - x[inside]).abs().max() > 0.025 + 1e-6:
        fail(
            f"erreur de fake_quantize dans la plage : attendu au plus scale / 2 = 0.025, obtenu "
            f"{(out[inside] - x[inside]).abs().max().item():.4f}"
        )
    big = fq(torch.tensor([100.0, -100.0]), 0.05)
    if not torch.allclose(big, torch.tensor([127 * 0.05, -128 * 0.05])):
        fail(f"saturation de ±100 avec scale 0.05 : attendu [6.35, -6.4], obtenu {big.tolist()}")
