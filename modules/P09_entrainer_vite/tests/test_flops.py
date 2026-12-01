"""Tests of P09.8 (modules/P09_entrainer_vite/katas/flops.py).

Oracle: torch.utils.flop_counter.FlopCounterMode, which counts the FLOPs PyTorch runs."""

import pytest
import torch
from torch import nn
from torch.utils.flop_counter import FlopCounterMode


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def counted(fn) -> int:
    with FlopCounterMode(display=False) as counter:
        fn()
    return counter.get_total_flops()


def test_linear_forward(kata):
    m = kata("flops")
    for batch, n_in, n_out in [(32, 64, 128), (1, 784, 10), (7, 3, 5)]:
        layer = nn.Linear(n_in, n_out)
        x = torch.randn(batch, n_in)
        expected = counted(lambda layer=layer, x=x: layer(x))
        got = m.linear_flops(batch, n_in, n_out)
        if got != expected:
            fail(
                f"linear_flops({batch}, {n_in}, {n_out}) : attendu {expected} (FlopCounterMode), "
                f"obtenu {got}"
            )


def test_linear_training_with_and_without_input_gradient(kata):
    m = kata("flops")
    batch, n_in, n_out = 16, 48, 24
    layer = nn.Linear(n_in, n_out)
    for needs in (True, False):
        x = torch.randn(batch, n_in, requires_grad=needs)
        expected = counted(lambda x=x: layer(x).sum().backward())
        got = m.linear_training_flops(batch, n_in, n_out, input_requires_grad=needs)
        if got != expected:
            fail(
                f"linear_training_flops(…, input_requires_grad={needs}) : attendu {expected}, "
                f"obtenu {got}"
            )


def test_mlp_training_step(kata, expect_error):
    m = kata("flops")
    sizes, batch = [20, 64, 32, 10], 50
    layers = []
    for n_in, n_out in zip(sizes, sizes[1:], strict=False):
        layers += [nn.Linear(n_in, n_out), nn.ReLU()]
    model = nn.Sequential(*layers[:-1])
    x = torch.randn(batch, sizes[0])
    expected = counted(lambda: model(x).sum().backward())
    got = m.mlp_training_flops(batch, sizes)
    if got != expected:
        fail(f"mlp_training_flops({batch}, {sizes}) : attendu {expected}, obtenu {got}")
    expect_error(ValueError, lambda: m.mlp_training_flops(8, [10]), "une seule largeur")


def test_conv2d_forward(kata):
    m = kata("flops")
    for batch, c_in, c_out, k, h, w in [
        (4, 3, 16, 3, 32, 40),
        (2, 16, 8, 1, 10, 10),
        (1, 8, 8, 5, 12, 9),
    ]:
        conv = nn.Conv2d(c_in, c_out, k, padding=k // 2)
        x = torch.randn(batch, c_in, h, w)
        expected = counted(lambda conv=conv, x=x: conv(x))
        got = m.conv2d_flops(batch, c_in, c_out, k, h, w)
        if got != expected:
            fail(
                f"conv2d_flops({batch}, {c_in}, {c_out}, {k}, {h}, {w}) : attendu {expected}, "
                f"obtenu {got}"
            )


def test_six_n_p_matches_an_mlp_without_biases(kata):
    m = kata("flops")
    batch = 20
    model = nn.Sequential(nn.Linear(32, 64, bias=False), nn.Linear(64, 10, bias=False))
    n_params = sum(p.numel() for p in model.parameters())
    x = torch.randn(batch, 32, requires_grad=True)  # so that the first layer counts 3 products
    expected = counted(lambda: model(x).sum().backward())
    got = m.six_n_p(n_params, batch)
    if got != expected:
        fail(f"six_n_p({n_params}, {batch}) : attendu {expected} (6 × P × N), obtenu {got}")
