"""Tests of P07.9 (modules/P07_pytorch_capot/katas/standardizer.py): a module with buffers.

Oracle: nn.BatchNorm1d(num_features, affine=False), same momentum and eps."""

import pytest
import torch
from torch import nn


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def make(kata, f=3, momentum=0.1):
    return kata("standardizer").RunningStandardizer(f, momentum=momentum)


def test_state_is_three_buffers_and_no_parameter(kata):
    module = make(kata)
    params = [name for name, _ in module.named_parameters()]
    if params:
        fail(f"paramètres du module : attendu aucun, obtenu {params}")
    keys = sorted(module.state_dict())
    expected = ["num_batches_tracked", "running_mean", "running_var"]
    if keys != expected:
        fail(
            f"clés de state_dict() : attendu {expected}, obtenu {keys} "
            "(les statistiques sont-elles enregistrées avec register_buffer ?)"
        )
    state = module.state_dict()
    if not (
        torch.equal(state["running_mean"], torch.zeros(3))
        and torch.equal(state["running_var"], torch.ones(3))
    ):
        fail("valeurs initiales : attendu running_mean = 0 et running_var = 1")
    tracked = state["num_batches_tracked"]
    if tracked.dtype != torch.long or tracked.dim() != 0 or tracked.item() != 0:
        fail(f"num_batches_tracked : attendu tensor(0) en int64 à 0 dimension, obtenu {tracked!r}")


def test_training_matches_batchnorm(kata):
    torch.manual_seed(0)
    mine, oracle = make(kata, f=4, momentum=0.2), nn.BatchNorm1d(4, affine=False, momentum=0.2)
    for step in range(5):
        x = torch.randn(8, 4) * (step + 1) + step
        got, expected = mine(x), oracle(x)
        if not torch.allclose(got, expected, atol=1e-5):
            fail(
                f"sortie en entraînement, lot {step} : attendu {expected[0].tolist()}…, "
                f"obtenu {got[0].tolist()}… (variance du lot divisée par N ?)"
            )
        for name in ("running_mean", "running_var"):
            g, e = getattr(mine, name), getattr(oracle, name)
            if not torch.allclose(g, e, atol=1e-5):
                fail(
                    f"{name} après le lot {step} : attendu {e.tolist()}, obtenu {g.tolist()}"
                    + (
                        " (variance non biaisée, divisée par N - 1 ?)"
                        if name == "running_var"
                        else ""
                    )
                )
    tracked = mine.num_batches_tracked.item()
    if tracked != 5:
        fail(f"num_batches_tracked après 5 lots : attendu 5, obtenu {tracked}")


def test_evaluation_uses_running_stats_and_changes_nothing(kata):
    torch.manual_seed(1)
    mine, oracle = make(kata), nn.BatchNorm1d(3, affine=False)
    for _ in range(3):
        x = torch.randn(10, 3) * 2 + 5
        mine(x), oracle(x)
    mine.eval(), oracle.eval()
    before = {k: v.clone() for k, v in mine.state_dict().items()}
    x = torch.randn(1, 3)  # a single example is fine in evaluation mode
    got, expected = mine(x), oracle(x)
    if not torch.allclose(got, expected, atol=1e-5):
        fail(f"sortie en évaluation : attendu {expected.tolist()}, obtenu {got.tolist()}")
    for k, v in mine.state_dict().items():
        if not torch.equal(v, before[k]):
            fail(f"{k} a changé en mode évaluation : attendu inchangé")


def test_buffers_follow_to_and_load_state_dict(kata):
    module = make(kata)
    module(torch.randn(6, 3))
    module64 = module.to(torch.float64)
    if module64.running_mean.dtype != torch.float64:
        fail(
            f"running_mean après .to(torch.float64) : attendu float64, obtenu "
            f"{module64.running_mean.dtype}"
        )
    fresh = make(kata)
    fresh.load_state_dict(module.state_dict())
    if not torch.allclose(fresh.running_var.double(), module.running_var):
        fail("load_state_dict : attendu les statistiques recopiées dans le nouveau module")


def test_gradients_flow_to_input_not_to_buffers(kata):
    module = make(kata)
    x = torch.randn(5, 3, requires_grad=True)
    out = module(x)
    for name, buf in module.named_buffers():
        if buf.requires_grad:
            fail(
                f"buffer {name} : attendu requires_grad=False, obtenu True "
                "(mise à jour faite hors de torch.no_grad() ?)"
            )
    (out * torch.arange(15.0).view(5, 3)).sum().backward()
    if x.grad is None or x.grad.abs().sum() == 0:
        fail("gradient de l'entrée : attendu non nul, obtenu rien")


def test_invalid_inputs(kata, expect_error):
    module = make(kata)
    expect_error(ValueError, lambda: module(torch.randn(4, 2)), "entrée à 2 colonnes pour F=3")
    expect_error(ValueError, lambda: module(torch.randn(4)), "entrée à 1 dimension")
    expect_error(ValueError, lambda: module(torch.randn(1, 3)), "un seul exemple en entraînement")
