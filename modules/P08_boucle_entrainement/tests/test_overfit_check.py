"""Tests of P08.10 (modules/P08_boucle_entrainement/katas/overfit_check.py).

The check is run on a healthy model, which must overfit, on two broken models, which must
not (their loss has a floor above the target), and on a frozen model, which must be refused."""

import math

import pytest
import torch
from torch import nn


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def batch(n: int = 32, d: int = 20, classes: int = 10, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, d, generator=g), torch.randint(0, classes, (n,), generator=g)


def healthy(d: int = 20, classes: int = 10) -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Linear(d, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, classes)
    )


class SoftmaxHead(nn.Module):
    """Broken: returns probabilities, then cross_entropy applies a second softmax."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.net = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 10), nn.Softmax(dim=1))

    def forward(self, x):
        return self.net(x)


class IgnoresInput(nn.Module):
    """Broken: the output does not depend on the input (a wrong variable in forward)."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.hidden = nn.Linear(20, 64)
        self.out = nn.Linear(64, 10)

    def forward(self, x):
        h = torch.relu(self.hidden(torch.zeros_like(x)))  # bug: zeros_like(x) instead of x
        return self.out(h)


def test_healthy_model_overfits_and_is_left_untouched(kata):
    m = kata("overfit_check")
    model = healthy()
    model.eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    x, y = batch()
    success, losses = m.overfit_one_batch(model, x, y, lr=1e-2, max_steps=300, target_loss=0.05)
    if success is not True:
        last = f"{losses[-1]:.3f}" if losses else "aucune"
        fail(f"modèle sain : attendu (True, …), obtenu ({success!r}, …) ; dernière loss {last}")
    if not (losses and losses[-1] < 0.05 <= min(losses[:-1], default=1.0) and len(losses) < 300):
        fail(
            f"losses : attendu un arrêt dès la première loss < 0.05, obtenu {len(losses)} valeurs, "
            f"les trois dernières {[round(v, 4) for v in losses[-3:]]}"
        )
    if abs(losses[0] - math.log(10)) > 0.6:
        fail(
            f"première loss : attendu la loss avant toute mise à jour (≈ ln 10 = 2.30), obtenu "
            f"{losses[0]:.3f}"
        )
    if model.training:
        fail("mode du modèle de l'appelant : attendu inchangé (eval), obtenu train")
    for name, value in model.state_dict().items():
        if not torch.equal(value, before[name]):
            fail(
                f"{name} du modèle de l'appelant : attendu inchangé (travaille sur une copie), "
                f"obtenu modifié"
            )


def test_softmax_before_cross_entropy_is_caught(kata):
    m = kata("overfit_check")
    x, y = batch()
    success, losses = m.overfit_one_batch(SoftmaxHead(), x, y, max_steps=150)
    floor = math.log(1 + 9 / math.e)
    if success is not False or len(losses) != 150:
        fail(
            f"modèle qui rend des probabilités : attendu (False, 150 losses), obtenu ({success!r}, "
            f"{len(losses)} losses)"
        )
    if min(losses) < floor - 1e-3:
        fail(
            f"loss minimale : attendu au moins {floor:.3f} (plancher d'une double softmax), "
            f"obtenu {min(losses):.3f}"
        )


def test_model_that_ignores_its_input_is_caught(kata):
    m = kata("overfit_check")
    x, y = batch()
    success, losses = m.overfit_one_batch(IgnoresInput(), x, y, max_steps=150)
    if success is not False or len(losses) != 150:
        fail(
            f"modèle dont la sortie ne dépend pas de l'entrée : attendu (False, 150 losses), "
            f"obtenu ({success!r}, {len(losses)} losses)"
        )


def test_model_without_trainable_parameter_raises(kata, expect_error):
    m = kata("overfit_check")
    model = healthy()
    model.requires_grad_(False)
    x, y = batch()
    expect_error(ValueError, lambda: m.overfit_one_batch(model, x, y), "modèle entièrement gelé")
