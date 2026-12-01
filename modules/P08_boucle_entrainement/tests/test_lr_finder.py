"""Tests of P08.11 (modules/P08_boucle_entrainement/katas/lr_finder.py).

Oracles: torch.logspace for the schedule; constant and NaN losses whose smoothed values are
known exactly; the stability limit of gradient descent on a quadratic loss, 2 / λmax."""

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def regression(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(256, 4, generator=g) * torch.tensor([1.0, 2.0, 0.5, 1.0])
    y = X @ torch.tensor([1.0, -2.0, 0.5, 3.0]) + 0.1 * torch.randn(256, generator=g)
    return X, y.unsqueeze(1)


def setup(seed: int = 0):
    torch.manual_seed(seed)
    model = nn.Linear(4, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    loader = DataLoader(
        TensorDataset(*regression()),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(1),
    )
    return model, optimizer, loader


def test_lr_schedule_is_geometric(kata, expect_error):
    m = kata("lr_finder")
    got = m.lr_schedule(1e-6, 1.0, 13)
    expected = torch.logspace(-6, 0, 13, dtype=torch.float64).tolist()
    if len(got) != 13 or any(abs(a - b) > 1e-9 * b for a, b in zip(got, expected, strict=True)):
        fail(f"lr_schedule(1e-6, 1.0, 13) : attendu {[f'{v:.0e}' for v in expected]}, obtenu {got}")
    expect_error(ValueError, lambda: m.lr_schedule(1e-2, 1e-3, 10), "start_lr > end_lr")
    expect_error(ValueError, lambda: m.lr_schedule(0.0, 1.0, 10), "start_lr = 0")
    expect_error(ValueError, lambda: m.lr_schedule(1e-3, 1.0, 1), "num_steps = 1")


def test_constant_loss_is_smoothed_without_bias(kata):
    m = kata("lr_finder")
    model, optimizer, loader = setup()

    def constant_loss(outputs, targets):
        return (outputs * 0.0).sum() + 1.0

    lrs, losses = m.lr_range_test(
        model, optimizer, constant_loss, loader, start_lr=1e-4, end_lr=1e-1, num_steps=20
    )
    if len(lrs) != 20 or len(losses) != 20:
        fail(
            f"loss constante, 20 pas : attendu 20 lrs et 20 losses, obtenu {len(lrs)} et "
            f"{len(losses)}"
        )
    if any(abs(v - 1.0) > 1e-9 for v in losses):
        fail(
            f"loss constante 1.0 lissée : attendu 1.0 à chaque pas (correction du biais), "
            f"obtenu {[round(v, 4) for v in losses[:4]]}…"
        )
    expected = m.lr_schedule(1e-4, 1e-1, 20)
    if lrs != expected:
        fail(f"lrs essayés : attendu lr_schedule(1e-4, 1e-1, 20), obtenu {lrs[:3]}…")


def test_non_finite_loss_stops_the_test(kata):
    m = kata("lr_finder")
    model, optimizer, loader = setup()
    calls = []

    def breaks_at_step_5(outputs, targets):
        calls.append(1)
        value = math.nan if len(calls) == 6 else 1.0
        return (outputs * 0.0).sum() + value

    lrs, losses = m.lr_range_test(model, optimizer, breaks_at_step_5, loader, num_steps=50)
    if len(losses) != 5 or len(lrs) != 5 or len(calls) != 6:
        fail(
            f"loss NaN au 6e pas : attendu un arrêt avec 5 valeurs enregistrées, obtenu "
            f"{len(losses)} valeurs après {len(calls)} appels de la loss"
        )


def test_model_and_optimizer_are_restored(kata):
    m = kata("lr_finder")
    model, optimizer, loader = setup()
    model.eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    m.lr_range_test(model, optimizer, F.mse_loss, loader, start_lr=1e-4, end_lr=1e-1, num_steps=30)
    for name, value in model.state_dict().items():
        if not torch.equal(value, before[name]):
            fail(f"{name} après le test : attendu les poids d'avant, obtenu des poids modifiés")
    if model.training:
        fail("mode du modèle après le test : attendu eval (son mode d'avant), obtenu train")
    if optimizer.state_dict()["state"]:
        fail(
            "état de l'optimiseur après le test : attendu vide comme avant (pas de momentum), "
            "obtenu des buffers de momentum"
        )
    if optimizer.param_groups[0]["lr"] != 0.1:
        fail(
            f"learning rate de l'optimiseur après le test : attendu 0.1 comme avant, obtenu "
            f"{optimizer.param_groups[0]['lr']}"
        )


def test_divergence_is_detected_and_the_suggestion_is_stable(kata):
    m = kata("lr_finder")
    X, y = regression()
    A = torch.cat([X, torch.ones(len(X), 1)], dim=1)
    hessian = 2 * A.T @ A / len(A)  # Hessian of the mean squared error
    limit = (
        2 / torch.linalg.eigvalsh(hessian).max().item()
    )  # plain gradient descent diverges beyond
    model, optimizer, loader = setup()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    lrs, losses = m.lr_range_test(
        model, optimizer, F.mse_loss, loader, start_lr=1e-5, end_lr=10.0, num_steps=120
    )
    if len(losses) >= 120 or lrs[-1] < limit:
        fail(
            f"jusqu'à lr = 10 : attendu un arrêt sur divergence après la limite de stabilité "
            f"({limit:.3f}), obtenu {len(losses)} pas, dernier lr {lrs[-1]:.3g}"
        )
    suggestion = m.suggest_lr(lrs, losses)
    if not (limit / 1000 < suggestion < limit):
        fail(
            f"suggestion : attendu entre {limit / 1000:.2e} et {limit:.3f} (limite de stabilité), "
            f"obtenu {suggestion:.3g}"
        )


def test_suggest_lr_on_a_known_curve(kata, expect_error):
    m = kata("lr_finder")
    lrs = torch.logspace(-6, 0, 61, dtype=torch.float64).tolist()
    x = torch.linspace(-6, 0, 61, dtype=torch.float64)
    # falls fastest at log10(lr) = -3, minimum at -1.5, explodes afterwards
    curve = 1 / (1 + torch.exp(3 * (x + 3))) + 0.1 + 5 * torch.clamp(x + 1.5, min=0) ** 2
    suggestion = m.suggest_lr(lrs, curve.tolist())
    if not (10**-2.51 <= suggestion <= 10**-2.49):
        fail(
            f"courbe dont le minimum est en lr = 10^-1.5 : attendu 10^-2.5 ≈ 3.16e-03, "
            f"obtenu {suggestion:.3g}"
        )
    third = m.suggest_lr(lrs, curve.tolist(), divisor=3.0)
    if abs(third - 10**-1.5 / 3) > 1e-9:
        fail(f"suggest_lr(…, divisor=3) : attendu {10**-1.5 / 3:.4g}, obtenu {third:.4g}")
    expect_error(
        ValueError,
        lambda: m.suggest_lr([1e-3, 1e-2, 1e-1, 1.0], [1.0, 2.0, 4.0, 8.0]),
        "minimum au premier point",
    )
    expect_error(
        ValueError,
        lambda: m.suggest_lr(lrs[:20], curve[:20].tolist()),
        "minimum au dernier point (la loss n'a jamais remonté)",
    )
