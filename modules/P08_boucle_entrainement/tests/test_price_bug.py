"""Tests of P08.16 (modules/P08_boucle_entrainement/katas/price_bug.py).

Oracle: the least-squares solution (torch.linalg.lstsq)."""

import pytest
import torch


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def data():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(200, 4, generator=g) * torch.tensor([1.0, 2.5, 0.5, 1.5])
    y = X @ torch.tensor([3.0, -1.0, 2.0, 0.5]) + 4.0 + 0.1 * torch.randn(200, generator=g)
    return X, y


def least_squares(X, y):
    A = torch.cat([X, torch.ones(len(X), 1)], dim=1)
    solution = torch.linalg.lstsq(A, y.unsqueeze(1)).solution.squeeze(1)
    return solution, ((A @ solution - y) ** 2).mean().item()


def test_default_learning_rate_converges(kata):
    train = kata("price_bug").train_price_model
    X, y = data()
    model, losses = train(X, y)
    solution, best = least_squares(X, y)
    if len(losses) != 300:
        fail(f"nombre de losses : attendu 300, obtenu {len(losses)}")
    if not losses[-1] <= 1.01 * best:
        fail(
            f"loss finale avec le learning rate par défaut : attendu au plus {1.01 * best:.4f} "
            f"(moindres carrés : {best:.4f}), obtenu {losses[-1]}"
        )
    got = torch.cat([model.weight.detach().squeeze(0), model.bias.detach()])
    if not torch.allclose(got, solution, atol=0.02):
        fail(
            f"poids : attendu {[round(v, 2) for v in solution.tolist()]}, obtenu "
            f"{[round(v, 2) for v in got.tolist()]}"
        )


def test_a_too_large_learning_rate_stops_loudly(kata, expect_error):
    train = kata("price_bug").train_price_model
    X, y = data()
    expect_error(FloatingPointError, lambda: train(X, y, lr=0.5), "train_price_model(lr=0.5)")
    try:
        train(X, y, lr=0.5)
    except FloatingPointError as error:
        message = str(error)
        if "0.5" not in message or not any(ch.isdigit() for ch in message.replace("0.5", "")):
            fail(
                f"message de l'erreur : attendu l'epoch et le learning rate (0.5), obtenu "
                f"{message!r}"
            )
