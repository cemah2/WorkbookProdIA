"""Tests of P08.14 (modules/P08_boucle_entrainement/katas/classifier_bug.py).

Oracle: the floor of a double softmax, log(1 + (C - 1) / e), that a correct model goes under."""

import math

import pytest
import torch
import torch.nn.functional as F


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def blobs(n_classes: int = 5, per_class: int = 40, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(n_classes, 2, generator=g) * 4
    X = torch.cat([c + 0.3 * torch.randn(per_class, 2, generator=g) for c in centers])
    y = torch.arange(n_classes).repeat_interleave(per_class)
    return X, y


def test_loss_goes_well_below_the_double_softmax_floor(kata):
    m = kata("classifier_bug")
    X, y = blobs()
    _, losses = m.train_classifier(X, y, n_classes=5, epochs=300)
    floor = math.log(1 + 4 / math.e)
    if losses[-1] > 0.05:
        fail(
            f"loss après 300 epochs sur des classes bien séparées : attendu moins de 0.05, obtenu "
            f"{losses[-1]:.3f} ; compare-la à log(1 + 4/e) = {floor:.3f} : pourquoi ne "
            f"peut-elle pas "
            f"descendre plus bas ?"
        )


def test_model_returns_logits_and_predict_proba_returns_probabilities(kata):
    m = kata("classifier_bug")
    X, y = blobs()
    model, _ = m.train_classifier(X, y, n_classes=5, epochs=100)
    model.eval()
    with torch.no_grad():
        outputs = model(X)
    probabilities = m.predict_proba(model, X)
    if not torch.allclose(probabilities.sum(dim=1), torch.ones(len(X)), atol=1e-5):
        fail(
            "predict_proba : attendu des lignes de somme 1, obtenu "
            f"{probabilities.sum(dim=1)[:3].tolist()}…"
        )
    if not torch.allclose(F.softmax(outputs, dim=1), probabilities, atol=1e-6):
        fail(
            "softmax(model(X)) comparé à predict_proba(model, X) : attendu les mêmes "
            "probabilités, obtenu des valeurs différentes"
        )
    accuracy = (probabilities.argmax(dim=1) == y).float().mean().item()
    if accuracy < 0.99:
        fail(f"accuracy d'entraînement : attendu au moins 0.99, obtenu {accuracy:.2f}")
