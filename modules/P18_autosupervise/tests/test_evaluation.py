"""Tests of P18.9 (linear probe and k-NN), katas/evaluation.py.

Oracles: scikit-learn's ``KNeighborsClassifier`` (cosine metric, weights ``exp(s / tau)``
given as a function of the distance) and ``LogisticRegression`` (the same convex problem,
with ``C = 1 / (N * weight_decay)``); hand-computed values."""

import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from torch import nn

# scikit-learn 1.6.1 passes options that SciPy 1.16 deprecates: not the learner's concern
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def toy_problem(n: int = 300, d: int = 20, k: int = 4, seed: int = 0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=generator)
    w = torch.randn(k, d, generator=generator)
    y = (x @ w.T + 0.7 * torch.randn(n, k, generator=generator)).argmax(dim=1)
    return x, y


# ---------------------------------------------------------------- standardize


def test_standardize_hand_example(kata):
    train = torch.tensor([[0.0, 10.0], [2.0, 30.0]])
    val = torch.tensor([[1.0, 20.0], [4.0, 50.0]])
    got = kata("evaluation").standardize(train, val)
    if not isinstance(got, tuple) or len(got) != 2:
        fail(
            f"standardize(train, val) : attendu un tuple de 2 tenseurs, obtenu {type(got).__name__}"
        )
    want_val = torch.tensor([[0.0, 0.0], [3.0, 3.0]])
    if not torch.allclose(got[1], want_val, atol=1e-4):
        fail(
            f"train [[0, 10], [2, 30]], val [[1, 20], [4, 50]] : attendu val → {want_val.tolist()} "
            f"(moyenne et écart-type du train, formule de la population), obtenu {got[1].tolist()}"
        )
    if not torch.allclose(got[0], torch.tensor([[-1.0, -1.0], [1.0, 1.0]]), atol=1e-4):
        fail(f"attendu train → [[-1, -1], [1, 1]], obtenu {got[0].tolist()}")


def test_standardize_several_sets(kata):
    torch.manual_seed(1)
    a, b, c = torch.randn(10, 3) * 5 + 2, torch.randn(4, 3), torch.randn(6, 3)
    got = kata("evaluation").standardize(a, b, c)
    if len(got) != 3 or [tuple(t.shape) for t in got] != [(10, 3), (4, 3), (6, 3)]:
        fail(
            "standardize(a, b, c) : attendu 3 tenseurs (10, 3), (4, 3), (6, 3), obtenu "
            f"{[tuple(t.shape) for t in got]}"
        )


# ---------------------------------------------------------------- k-NN


def test_knn_uses_cosine(kata):
    train = torch.tensor([[4.0, 2.0, 2.0], [2.0, 1.0, 0.0]])
    got = kata("evaluation").knn_classify(
        train, torch.tensor([0, 1]), torch.tensor([[2.0, 1.0, 1.0]]), k=1
    )
    if got.tolist() != [0]:
        fail(
            f"requête (2, 1, 1), voisins (4, 2, 2) classe 0 et (2, 1, 0) classe 1, k = 1 : attendu "
            f"[0] (cosinus 1 ; la distance euclidienne choisirait 1), obtenu {got.tolist()}"
        )


def test_knn_weights_by_similarity(kata):
    train = torch.tensor([[1.0, 0.0], [0.5, 0.866], [0.5, -0.866]])
    labels = torch.tensor([0, 1, 1])
    got = kata("evaluation").knn_classify(
        train, labels, torch.tensor([[1.0, 0.0]]), k=3, temperature=0.07
    )
    if got.tolist() != [0]:
        fail(
            f"un voisin de classe 0 au cosinus 1, deux de classe 1 au cosinus 0,5, tau = 0,07 : "
            f"attendu [0] (exp(1/tau) > 2 exp(0,5/tau)), obtenu {got.tolist()} (un vote à la "
            "majorité "
            "?)"
        )


def test_knn_tie_goes_to_smallest_class(kata):
    train = torch.tensor([[1.0, 1.0], [1.0, -1.0]])
    got = kata("evaluation").knn_classify(
        train, torch.tensor([2, 1]), torch.tensor([[1.0, 0.0]]), k=2, num_classes=3
    )
    if got.tolist() != [1]:
        fail(
            "deux voisins à égalité, classes 2 et 1 : attendu [1] (le plus petit indice), obtenu "
            f"{got.tolist()}"
        )


@pytest.mark.parametrize(("k", "tau"), [(1, 0.07), (5, 0.07), (20, 0.5)])
def test_knn_matches_sklearn(kata, k, tau):
    x, y = toy_problem()
    queries = torch.randn(60, x.shape[1], generator=torch.Generator().manual_seed(9))
    got = kata("evaluation").knn_classify(x, y, queries, k=k, temperature=tau)
    oracle = KNeighborsClassifier(
        n_neighbors=k, metric="cosine", algorithm="brute", weights=lambda d: np.exp((1 - d) / tau)
    ).fit(x.numpy(), y.numpy())
    want = oracle.predict(queries.numpy())
    agree = float((got.numpy() == want).mean()) if got.shape == (60,) else 0.0
    if agree < 1.0:
        fail(
            f"k = {k}, tau = {tau} : attendu les prédictions de KNeighborsClassifier (cosinus, "
            "poids "
            f"exp(s/tau)), obtenu {agree:.0%} d'accord"
        )


def test_knn_errors(kata, expect_error):
    knn = kata("evaluation").knn_classify
    x, y = toy_problem(n=10)
    expect_error(ValueError, lambda: knn(x, y, x, k=11), "knn_classify avec k = 11 pour 10 images")
    expect_error(
        ValueError, lambda: knn(x, y, x, k=3, temperature=0.0), "knn_classify avec tau = 0"
    )
    expect_error(
        ValueError, lambda: knn(x, y[:5], x, k=3), "knn_classify avec 5 étiquettes pour 10 images"
    )


# ---------------------------------------------------------------- linear probe


@pytest.mark.parametrize("weight_decay", [1e-1, 1e-2, 1e-3])
def test_linear_probe_matches_sklearn(kata, weight_decay):
    x, y = toy_problem()
    probe = kata("evaluation").linear_probe(x, y, num_classes=4, weight_decay=weight_decay)
    if not isinstance(probe, nn.Linear) or probe.weight.shape != (4, 20):
        fail(f"attendu un nn.Linear(20, 4), obtenu {probe}")
    oracle = LogisticRegression(C=1 / (len(x) * weight_decay), max_iter=10_000, tol=1e-10)
    oracle.fit(x.numpy(), y.numpy())
    gap_w = float(np.abs(probe.weight.detach().numpy() - oracle.coef_).max())
    with torch.no_grad():
        probs = torch.softmax(probe(x), dim=1).numpy()
    gap_p = float(np.abs(probs - oracle.predict_proba(x.numpy())).max())
    if gap_w > 5e-3 * max(1.0, float(np.abs(oracle.coef_).max())) or gap_p > 1e-3:
        fail(
            f"weight_decay = {weight_decay} : attendu la solution de LogisticRegression(C = "
            f"1/(N wd)), obtenu un écart de {gap_w:.1e} sur W et de {gap_p:.1e} sur les "
            f"probabilités (la pénalité porte sur W seul, la loss est une moyenne)"
        )


def test_linear_probe_accepts_inference_tensors(kata):
    x, y = toy_problem(n=80)
    with torch.inference_mode():
        x_inf = x * 1.0  # an inference tensor, as features computed under inference_mode
    try:
        probe = kata("evaluation").linear_probe(x_inf, y, num_classes=4)
    except RuntimeError as error:
        fail(
            "features calculées sous torch.inference_mode() : attendu une sonde entraînée, obtenu "
            "RuntimeError "
            f"({error})"
        )
    if any(p.requires_grad for p in probe.parameters()):
        fail(
            "attendu une sonde rendue sans gradient requis (requires_grad=False), obtenu des "
            "paramètres "
            "entraînables"
        )


def test_linear_probe_learns(kata):
    x, y = toy_problem(n=400)
    probe = kata("evaluation").linear_probe(x, y, num_classes=4, weight_decay=1e-3)
    with torch.no_grad():
        accuracy = float((probe(x).argmax(1) == y).float().mean())
    if accuracy < 0.8:
        fail(
            "problème presque linéaire : attendu une précision d'entraînement d'au moins 80 %, "
            "obtenu "
            f"{accuracy:.0%}"
        )


def test_linear_probe_errors(kata, expect_error):
    probe = kata("evaluation").linear_probe
    x, y = toy_problem(n=20)
    expect_error(
        ValueError, lambda: probe(x, y, 4, weight_decay=0.0), "linear_probe avec weight_decay = 0"
    )
    expect_error(
        ValueError, lambda: probe(x, y[:10], 4), "linear_probe avec 10 étiquettes pour 20 images"
    )
