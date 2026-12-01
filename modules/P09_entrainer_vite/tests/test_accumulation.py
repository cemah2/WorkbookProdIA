"""Tests of P09.10 (modules/P09_entrainer_vite/katas/accumulation.py).

Oracle: the gradient and the step of the whole batch, computed in one go."""

import copy

import pytest
import torch
import torch.nn.functional as F
from torch import nn


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


class SpyMLP(nn.Module):
    """An MLP that records the size of every batch it sees."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.net = nn.Sequential(nn.Linear(12, 32), nn.Tanh(), nn.Linear(32, 5))
        self.seen: list[int] = []

    def forward(self, x):
        self.seen.append(len(x))
        return self.net(x)


def data(n: int = 50):
    g = torch.Generator().manual_seed(1)
    return torch.randn(n, 12, generator=g), torch.randint(0, 5, (n,), generator=g)


def full_batch_gradients(model, x, y):
    reference = copy.deepcopy(model)
    reference.zero_grad()
    loss = F.cross_entropy(reference(x), y)
    loss.backward()
    return {n: p.grad.clone() for n, p in reference.named_parameters()}, loss.item()


@pytest.mark.parametrize("micro", [1, 7, 10, 50, 64])
def test_same_gradient_as_the_whole_batch(kata, micro):
    m = kata("accumulation")
    model = SpyMLP()
    x, y = data(50)
    expected, expected_loss = full_batch_gradients(model, x, y)
    for p in model.parameters():  # leftovers from a previous step, to be cleared first
        p.grad = torch.ones_like(p)
    model.seen.clear()
    loss = m.accumulate_gradients(model, F.cross_entropy, x, y, micro)
    if abs(loss - expected_loss) > 1e-5:
        fail(
            f"micro-batches de {micro} : loss rendue, attendu {expected_loss:.6f} (moyenne sur les "
            f"50 exemples), obtenu {loss}"
        )
    for name, p in model.named_parameters():
        if p.grad is None or not torch.allclose(p.grad, expected[name], atol=1e-6, rtol=1e-5):
            gap = None if p.grad is None else (p.grad - expected[name]).abs().max().item()
            fail(
                f"micro-batches de {micro} : gradient de {name}, attendu celui du batch entier, "
                f"obtenu un écart de {gap}"
            )
    sizes = [n for n in model.seen if n > 0]
    if max(sizes) > micro or sum(sizes) != 50:
        fail(
            f"micro-batches de {micro} : tailles vues par le modèle, attendu au plus {micro} et "
            f"50 en tout, obtenu {model.seen}"
        )


def test_one_accumulated_step_equals_one_big_step(kata, expect_error):
    m = kata("accumulation")
    x, y = data(48)
    big, small = SpyMLP(), SpyMLP()
    opt_big = torch.optim.SGD(big.parameters(), lr=0.1, momentum=0.9)
    opt_small = torch.optim.SGD(small.parameters(), lr=0.1, momentum=0.9)
    for _ in range(3):
        opt_big.zero_grad()
        F.cross_entropy(big(x), y).backward()
        opt_big.step()
        m.train_step_accumulated(small, opt_small, F.cross_entropy, x, y, micro_batch_size=16)
    for (name, a), b in zip(big.named_parameters(), small.parameters(), strict=True):
        if not torch.allclose(a, b, atol=1e-5):
            fail(
                f"après 3 pas accumulés : {name} attendu égal au pas sur le batch entier, "
                f"obtenu un "
                f"écart de {(a - b).abs().max().item():.2e}"
            )
    expect_error(
        ValueError,
        lambda: m.accumulate_gradients(small, F.cross_entropy, x, y, 0),
        "micro_batch_size=0",
    )
