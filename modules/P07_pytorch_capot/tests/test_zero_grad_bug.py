"""Tests of P07.14 (modules/P07_pytorch_capot/katas/zero_grad_bug.py): a training loop.

Oracle: the least-squares solution (torch.linalg.lstsq)."""

import pytest
import torch


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def data(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(100, 3, generator=g)
    y = X @ torch.tensor([2.0, -1.0, 0.5]) + 0.3 + 0.01 * torch.randn(100, generator=g)
    return X, y


def least_squares(X, y):
    A = torch.cat([X, torch.ones(len(X), 1)], dim=1)
    solution = torch.linalg.lstsq(A, y.unsqueeze(1)).solution.squeeze(1)
    return solution[:-1], solution[-1]


def test_losses_decrease_steadily(kata):
    train = kata("zero_grad_bug").train_regression
    _, losses = train(*data(), epochs=60, lr=0.1)
    if len(losses) != 60:
        fail(f"nombre de losses : attendu 60 (une par epoch), obtenu {len(losses)}")
    for epoch, (before, after) in enumerate(zip(losses, losses[1:], strict=False), start=1):
        if after > before + 1e-7:
            fail(
                f"loss à l'epoch {epoch} puis {epoch + 1} : attendu une baisse à chaque pas "
                f"(descente de gradient, petit learning rate), obtenu {before:.4f} puis "
                f"{after:.4f}"
            )


def test_reaches_the_least_squares_solution(kata):
    train = kata("zero_grad_bug").train_regression
    X, y = data()
    model, losses = train(X, y, epochs=200, lr=0.1)
    w, b = least_squares(X, y)
    got_w, got_b = model.weight.detach().squeeze(0), model.bias.detach().squeeze()
    if not (torch.allclose(got_w, w, atol=1e-2) and abs(got_b - b) < 1e-2):
        fail(
            f"poids après 200 epochs : attendu w≈{[round(v, 3) for v in w.tolist()]} et "
            f"b≈{b.item():.3f} (moindres carrés), obtenu w={[round(v, 3) for v in got_w.tolist()]} "
            f"et b={got_b.item():.3f}"
        )
    if losses[-1] > 1e-3:
        fail(f"loss finale : attendu moins de 0.001, obtenu {losses[-1]:.4f}")
