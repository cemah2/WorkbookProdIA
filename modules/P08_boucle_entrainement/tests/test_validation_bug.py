"""Tests of P08.13 (modules/P08_boucle_entrainement/katas/validation_bug.py).

The kata: an evaluation function.

Oracle: the same model measured by hand in eval mode."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def setup():
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(8, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(0.5), nn.Linear(32, 4)
    )
    g = torch.Generator().manual_seed(1)
    X, y = torch.randn(100, 8, generator=g), torch.randint(0, 4, (100,), generator=g)
    with torch.no_grad():  # a few "training" batches so the running statistics are not trivial
        for _ in range(3):
            model(torch.randn(64, 8, generator=g) * 2 + 1)
    return model, X, y, DataLoader(TensorDataset(X, y), batch_size=32)


def test_matches_the_eval_mode_measure_and_restores_train_mode(kata):
    evaluate = kata("validation_bug").evaluate
    model, X, y, loader = setup()
    model.train()
    loss, accuracy = evaluate(model, loader)
    if not model.training:
        fail("mode après evaluate sur un modèle en train : attendu train, obtenu eval")
    model.eval()
    with torch.no_grad():
        logits = model(X)
    expected_loss = F.cross_entropy(logits, y).item()
    expected_acc = (logits.argmax(1) == y).float().mean().item()
    if abs(loss - expected_loss) > 1e-5 or abs(accuracy - expected_acc) > 1e-6:
        fail(
            f"(loss, accuracy) : attendu ({expected_loss:.4f}, {expected_acc:.2f}) comme en mode "
            f"évaluation, obtenu ({loss:.4f}, {accuracy:.2f})"
        )


def test_same_result_twice_and_model_unchanged(kata):
    evaluate = kata("validation_bug").evaluate
    model, _, _, loader = setup()
    model.train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    first, second = evaluate(model, loader), evaluate(model, loader)
    if first != second:
        fail(f"deux appels de suite : attendu le même résultat, obtenu {first} puis {second}")
    for name, value in model.state_dict().items():
        if not torch.equal(value, before[name]):
            fail(
                f"{name} après evaluate : attendu inchangé, obtenu modifié (la validation a "
                f"changé le modèle)"
            )
    model.eval()
    evaluate(model, loader)
    if model.training:
        fail("mode après evaluate sur un modèle en eval : attendu eval, obtenu train")
