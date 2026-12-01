"""Tests of P08.9 (modules/P08_boucle_entrainement/katas/initial_loss.py).

Oracles: math.log, the entropy computed by hand, F.cross_entropy on the whole data set."""

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def close(a: float, b: float, tol: float = 1e-6) -> bool:
    return abs(a - b) <= tol * max(1.0, abs(b))


def test_expected_initial_loss_uniform_and_prior(kata, expect_error):
    m = kata("initial_loss")
    cases = [
        ([50, 50], False, math.log(2)),
        ([10] * 10, False, math.log(10)),
        ([90, 10], False, math.log(2)),
        ([90, 10], True, -(0.9 * math.log(0.9) + 0.1 * math.log(0.1))),
        ([1, 1, 1, 1], True, math.log(4)),
    ]
    for counts, prior, expected in cases:
        got = m.expected_initial_loss(counts, prior_bias=prior)
        if not isinstance(got, float) or not close(got, expected):
            fail(
                f"expected_initial_loss({counts}, prior_bias={prior}) : attendu {expected:.6f}, "
                f"obtenu {got!r}"
            )
    expect_error(ValueError, lambda: m.expected_initial_loss([5, 0, 3]), "une classe sans exemple")
    expect_error(ValueError, lambda: m.expected_initial_loss([]), "aucune classe")


def test_class_frequencies(kata):
    m = kata("initial_loss")
    got = m.class_frequencies([1, 3])
    if got.dtype != torch.float64 or got.tolist() != [0.25, 0.75]:
        fail(f"class_frequencies([1, 3]) : attendu tensor([0.25, 0.75]) en float64, obtenu {got!r}")


def test_measure_initial_loss_is_a_mean_over_examples(kata, expect_error):
    m = kata("initial_loss")
    torch.manual_seed(0)
    X = torch.randn(70, 5)
    y = torch.randint(0, 3, (70,))
    model = nn.Sequential(nn.Linear(5, 8), nn.BatchNorm1d(8), nn.Dropout(0.5), nn.Linear(8, 3))
    model.train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    loader = DataLoader(TensorDataset(X, y), batch_size=32)  # 32 + 32 + 6: unequal batches
    got = m.measure_initial_loss(model, loader)
    model.eval()
    with torch.no_grad():
        expected = F.cross_entropy(model(X), y).item()
    if not close(got, expected, 1e-5):
        fail(
            f"loss initiale moyenne : attendu {expected:.6f} (moyenne sur les 70 exemples, en mode "
            f"évaluation), obtenu {got!r}"
        )
    model.train()
    second = m.measure_initial_loss(model, loader)
    if not model.training:
        fail("mode du modèle après la mesure : attendu train (son mode d'avant), obtenu eval")
    if second != got:
        fail(f"deux mesures de suite : attendu la même valeur, obtenu {got} puis {second}")
    for name, value in model.state_dict().items():
        if not torch.equal(value, before[name]):
            fail(f"{name} après la mesure : attendu inchangé, obtenu modifié")
    expect_error(ValueError, lambda: m.measure_initial_loss(model, []), "aucun batch")


def test_prior_initialization_gives_the_entropy(kata, expect_error):
    m = kata("initial_loss")
    counts = [137, 403, 410, 482, 501, 594]  # the six classes of TriVision
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(12, 32), nn.ReLU(), nn.Linear(32, 6))
    m.init_last_layer_with_priors(model[2], counts)
    if model[2].weight.requires_grad is False or model[2].bias.dtype != torch.float32:
        fail(
            "après l'initialisation : attendu des paramètres float32 qui demandent toujours un "
            "gradient"
        )
    X = torch.randn(200, 12)
    probabilities = F.softmax(model(X), dim=1).detach()
    p = torch.tensor(counts, dtype=torch.float32) / sum(counts)
    if not torch.allclose(probabilities, p.expand(200, 6), atol=1e-6):
        fail(
            f"probabilités prédites pour une entrée quelconque : attendu les fréquences "
            f"{[round(v, 3) for v in p.tolist()]}, obtenu "
            f"{[round(v, 3) for v in probabilities[0].tolist()]}"
        )
    y = torch.multinomial(p, 20000, replacement=True, generator=torch.Generator().manual_seed(2))
    loss = F.cross_entropy(model(torch.randn(20000, 12)), y).item()
    entropy = m.expected_initial_loss(counts, prior_bias=True)
    if abs(loss - entropy) > 0.02 or entropy >= math.log(6):
        fail(
            f"loss initiale avec les priors : attendu ≈ {entropy:.3f} (< ln 6 = "
            f"{math.log(6):.3f}), "
            f"obtenu {loss:.3f}"
        )
    expect_error(
        ValueError,
        lambda: m.init_last_layer_with_priors(nn.Linear(4, 3), counts),
        "une couche à 3 sorties pour 6 classes",
    )
    expect_error(
        ValueError,
        lambda: m.init_last_layer_with_priors(nn.Linear(4, 6, bias=False), counts),
        "une couche sans biais",
    )
