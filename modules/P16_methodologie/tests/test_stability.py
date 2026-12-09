"""Tests of P16.7 (katas/stability.py): gradient clipping and spike detection.

Oracle: ``torch.nn.utils.clip_grad_norm_`` of PyTorch 2.11 (same norm, same clipped gradients),
on models with several parameters, missing gradients, and the 1, 2 and infinite norms; spikes
on hand-made curves."""

import math

import pytest
import torch
from torch import nn


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def twin_models(seed=0, scale=1.0):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(5, 4), nn.ReLU(), nn.Linear(4, 3))
    twin = nn.Sequential(nn.Linear(5, 4), nn.ReLU(), nn.Linear(4, 3))
    twin.load_state_dict(model.state_dict())
    x = torch.randn(8, 5) * scale
    for m in (model, twin):
        m(x).pow(2).sum().backward()
    return model, twin


@pytest.mark.parametrize("max_norm", [0.5, 1.0, 1e6])
@pytest.mark.parametrize("norm_type", [2.0, 1.0, float("inf")])
def test_clip_matches_pytorch(kata, max_norm, norm_type):
    model, twin = twin_models(1, scale=3.0)
    got = kata("stability").clip_grad_norm(model.parameters(), max_norm, norm_type)
    want = torch.nn.utils.clip_grad_norm_(twin.parameters(), max_norm, norm_type)
    if not isinstance(got, torch.Tensor) or got.ndim != 0:
        fail(f"clip_grad_norm : attendu un tenseur à 0 dimension (la norme), obtenu {got!r}")
    if not torch.allclose(got, want, rtol=1e-5):
        fail(
            f"norme totale (max_norm={max_norm}, norm_type={norm_type}) : attendu "
            f"{want.item():.5f} (avant l'écrêtage), obtenu {got.item():.5f}"
        )
    for (name, p), q in zip(model.named_parameters(), twin.parameters(), strict=True):
        if not torch.allclose(p.grad, q.grad, rtol=1e-5, atol=1e-8):
            fail(
                f"gradient de {name} après l'écrêtage (max_norm={max_norm}, "
                f"norm_type={norm_type}) : attendu celui de PyTorch, obtenu un écart max de "
                f"{(p.grad - q.grad).abs().max().item():.3g}"
            )


def test_clip_keeps_direction_and_reaches_max_norm(kata):
    p = nn.Parameter(torch.zeros(2))
    p.grad = torch.tensor([3.0, 4.0])
    total = kata("stability").clip_grad_norm(p, 1.0)
    if not math.isclose(total.item(), 5.0, rel_tol=1e-6):
        fail(f"gradient (3, 4) : attendu une norme rendue de 5 (avant), obtenu {total.item()}")
    if not torch.allclose(p.grad, torch.tensor([0.6, 0.8]), atol=1e-5):
        fail(
            f"gradient (3, 4), max_norm = 1 : attendu (0.6, 0.8), même direction et norme 1, "
            f"obtenu {[round(v, 4) for v in p.grad.tolist()]}"
        )


def test_clip_ignores_missing_gradients_and_empty(kata):
    clip = kata("stability").clip_grad_norm
    a, b = nn.Parameter(torch.ones(3)), nn.Parameter(torch.ones(2))
    b.grad = torch.tensor([6.0, 8.0])
    total = clip([a, b], 2.0)
    if not math.isclose(total.item(), 10.0, rel_tol=1e-6) or a.grad is not None:
        fail(
            f"un paramètre sans gradient : attendu une norme de 10 et a.grad laissé à None, "
            f"obtenu {total.item()} et {a.grad}"
        )
    empty = clip([nn.Parameter(torch.ones(2))], 1.0)
    if not isinstance(empty, torch.Tensor) or empty.item() != 0.0:
        fail(f"aucun gradient : attendu torch.tensor(0.), obtenu {empty!r}")


def test_clip_nonfinite(kata, expect_error):
    clip = kata("stability").clip_grad_norm
    p = nn.Parameter(torch.ones(3))
    p.grad = torch.tensor([1.0, float("inf"), 1.0])
    expect_error(
        RuntimeError,
        lambda: clip([p], 1.0, error_if_nonfinite=True),
        "un gradient infini avec error_if_nonfinite=True",
    )
    q = nn.Parameter(torch.ones(2))
    q.grad = torch.tensor([float("nan"), 1.0])
    total = clip([q], 1.0)
    if not math.isnan(total.item()) or not torch.isnan(q.grad).all():
        fail(
            f"un NaN sans error_if_nonfinite : attendu une norme NaN et des gradients NaN "
            f"(comme PyTorch), obtenu {total.item()} et {q.grad.tolist()}"
        )


def test_clip_rejects_bad_max_norm(kata, expect_error):
    p = nn.Parameter(torch.ones(2))
    p.grad = torch.ones(2)
    f = kata("stability").clip_grad_norm
    expect_error(ValueError, lambda: f([p], 0.0), "clip_grad_norm avec max_norm = 0")


def test_spikes_basic(kata):
    find = kata("stability").find_spikes
    got = find([1.0, 1.1, 0.9, 1.0, 5.0, 1.0], window=3, factor=3.0)
    if got != [4]:
        fail(f"find_spikes([1, 1.1, 0.9, 1, 5, 1], window=3, factor=3) : attendu [4], obtenu {got}")


def test_spikes_median_ignores_previous_spike(kata):
    find = kata("stability").find_spikes
    values = [1.0] * 10 + [50.0] + [1.0, 1.0] + [20.0] + [1.0] * 5
    got = find(values, window=5, factor=3.0)
    if got != [10, 13]:
        fail(
            f"deux pics à 3 pas d'écart (window=5) : attendu [10, 13] (la médiane ignore le "
            f"premier pic, une moyenne le masquerait), obtenu {got}"
        )


def test_spikes_first_steps_and_nonfinite(kata):
    find = kata("stability").find_spikes
    values = [9.0, 1.0, 1.0, 1.0, float("nan"), 1.0, float("inf"), 1.0]
    got = find(values, window=3, factor=3.0)
    if got != [4, 6]:
        fail(
            f"un NaN et un infini après 3 pas : attendu [4, 6] (le 9 du pas 0 n'a pas "
            f"d'historique, il n'est pas signalé), obtenu {got}"
        )
    got = find([1.0, 1.0, 1.0, 1.0, float("nan"), 4.0, 1.0, 1.0], window=4, factor=3.0)
    if got != [4, 5]:
        fail(
            f"un NaN au pas 4, puis 4.0 (window=4) : attendu [4, 5] (le NaN est laissé hors de la "
            f"médiane du pas 5), obtenu {got}"
        )
    got = find([1.0, float("nan"), float("nan"), 5.0], window=2, factor=3.0)
    if got != [2]:
        fail(
            f"fenêtre sans aucune valeur finie au pas 3 (window=2) : attendu [2] (le pas 3 n'est "
            f"pas comparé), obtenu {got}"
        )
    if find([1.0, 2.0], window=5) != []:
        fail(f"courbe plus courte que la fenêtre : attendu [], obtenu {find([1.0, 2.0], window=5)}")


def test_spikes_decreasing_loss_has_none(kata):
    losses = [0.3 + 2.0 * math.exp(-i / 200) + 0.02 * math.sin(i) for i in range(1000)]
    got = kata("stability").find_spikes(losses, window=50, factor=3.0)
    if got:
        fail(f"une loss qui décroît doucement : attendu aucun pic, obtenu {got[:5]}…")


def test_spikes_rejects_bad_window(kata, expect_error):
    f = kata("stability").find_spikes
    expect_error(ValueError, lambda: f([1.0, 2.0], window=0), "find_spikes avec window = 0")
