"""Tests of P07.11 (modules/P07_pytorch_capot/katas/count_params.py): counting parameters.

Oracles: sizes computed by hand from the layer shapes."""

import pytest
import torch
from torch import nn


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def test_mlp_formula(kata):
    formula = kata("count_params").mlp_parameter_count
    for sizes, bias in [
        ((784, 128, 10), True),
        ((4, 8, 8, 2), True),
        ((10, 1), False),
        ((3, 5, 7, 2, 9), False),
    ]:
        layers = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:], strict=True):
            layers += [nn.Linear(n_in, n_out, bias=bias), nn.ReLU()]
        expected = sum(p.numel() for p in nn.Sequential(*layers).parameters())
        got = formula(sizes, bias=bias)
        if got != expected:
            fail(f"mlp_parameter_count({sizes}, bias={bias}) : attendu {expected}, obtenu {got}")


def test_count_with_frozen_and_buffers(kata):
    count = kata("count_params").count_parameters
    model = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8), nn.Linear(8, 2))
    if count(model) != 40 + 16 + 18:
        fail(
            f"count_parameters (Linear 4→8, BatchNorm1d(8), Linear 8→2) : attendu 74, obtenu "
            f"{count(model)} (les buffers de la batchnorm ne sont pas des paramètres)"
        )
    model[0].requires_grad_(False)
    if count(model) != 74:
        fail(
            f"count_parameters après gel de la couche 0 : attendu 74 (tous), obtenu {count(model)}"
        )
    got = count(model, trainable_only=True)
    if got != 34:
        fail(
            f"count_parameters(trainable_only=True) après gel de la couche 0 : attendu 34, "
            f"obtenu {got}"
        )


def test_shared_parameters_count_once(kata):
    count = kata("count_params").count_parameters
    shared = nn.Linear(5, 5)
    model = nn.Sequential(shared, nn.Tanh(), shared)
    if count(model) != 30:
        fail(f"une Linear(5, 5) utilisée deux fois : attendu 30 paramètres, obtenu {count(model)}")

    class Tied(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(10, 4)
            self.out = nn.Linear(4, 10, bias=False)
            self.out.weight = self.embed.weight  # weight tying, as in language models

    if count(Tied()) != 40:
        fail(f"embedding 10×4 et sortie aux poids liés : attendu 40, obtenu {count(Tied())}")


def test_by_child(kata):
    by_child = kata("count_params").parameters_by_child
    model = nn.Sequential(
        nn.Linear(3, 4), nn.ReLU(), nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 1))
    )
    expected = {"0": 16, "1": 0, "2": 25}
    got = by_child(model)
    if got != expected:
        fail(f"parameters_by_child : attendu {expected}, obtenu {got}")

    class WithOwn(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.ones(3))
            self.fc = nn.Linear(3, 2)

    got = by_child(WithOwn())
    if got != {"fc": 8, "": 3}:
        fail(
            f"parameters_by_child avec un paramètre propre au modèle : attendu {{'fc': 8, '': 3}}, "
            f"obtenu {got}"
        )


def test_size_in_bytes(kata):
    size = kata("count_params").model_size_bytes
    model = nn.Sequential(nn.Linear(4, 8), nn.BatchNorm1d(8))
    params = (32 + 8 + 8 + 8) * 4
    buffers = (8 + 8) * 4 + 8  # running_mean, running_var (float32), num_batches_tracked (int64)
    if size(model) != params + buffers:
        fail(f"model_size_bytes : attendu {params + buffers} octets, obtenu {size(model)}")
    if size(model, include_buffers=False) != params:
        fail(
            f"model_size_bytes(include_buffers=False) : attendu {params}, obtenu "
            f"{size(model, include_buffers=False)}"
        )
    half = nn.Linear(100, 10).to(torch.bfloat16)
    if size(half) != 1010 * 2:
        fail(f"Linear(100, 10) en bfloat16 : attendu {1010 * 2} octets, obtenu {size(half)}")
    shared = nn.Linear(5, 5)
    got = size(nn.Sequential(shared, shared))
    if got != 30 * 4:
        fail(f"Linear partagée : attendu {30 * 4} octets, obtenu {got}")
