"""Tests of P09.9 (modules/P09_entrainer_vite/katas/memory.py).

Oracles: the state of a real AdamW after one step, and the activations of a small MLP
computed by hand (its first layer saves its input, the ReLU saves its output, which the
second layer saves too: the same storage)."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def mlp(seed: int = 0) -> nn.Sequential:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 10))


def test_tensor_and_parameter_bytes(kata):
    m = kata("memory")
    for t, expected in [
        (torch.zeros(3, 4), 48),
        (torch.zeros(10, dtype=torch.float16), 20),
        (torch.zeros(5, dtype=torch.int64), 40),
    ]:
        if m.tensor_bytes(t) != expected:
            fail(
                f"tensor_bytes({tuple(t.shape)}, {t.dtype}) : attendu {expected}, obtenu "
                f"{m.tensor_bytes(t)}"
            )
    model = mlp()
    shared = nn.Sequential(model, model)  # the same layers twice: shared parameters
    expected = (20 * 64 + 64 + 64 * 10 + 10) * 4
    if m.parameter_bytes(model) != expected or m.parameter_bytes(shared) != expected:
        fail(
            f"parameter_bytes : attendu {expected} (paramètres partagés comptés une fois), obtenu "
            f"{m.parameter_bytes(model)} et {m.parameter_bytes(shared)}"
        )


def test_optimizer_state_matches_the_estimate(kata, expect_error):
    m = kata("memory")
    model = mlp()
    n_params = sum(p.numel() for p in model.parameters())
    for name, optimizer, states in [
        ("adamw", torch.optim.AdamW(model.parameters(), lr=1e-3), 2),
        ("sgd_momentum", torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9), 1),
        ("sgd", torch.optim.SGD(model.parameters(), lr=1e-2), 0),
    ]:
        if m.optimizer_state_bytes(optimizer) != 0:
            fail(
                f"{name} avant le premier pas : attendu 0 octet d'état, obtenu "
                f"{m.optimizer_state_bytes(optimizer)}"
            )
        F.cross_entropy(model(torch.randn(8, 20)), torch.randint(0, 10, (8,))).backward()
        optimizer.step()
        oracle = sum(
            v.numel() * v.element_size()
            for s in optimizer.state.values()
            for v in s.values()
            if torch.is_tensor(v)
        )
        measured = m.optimizer_state_bytes(optimizer)
        if measured != oracle:
            fail(
                f"optimizer_state_bytes({name}) après un pas : attendu {oracle}, obtenu {measured}"
            )
        estimate = m.estimate_training_bytes(n_params, name)
        if (
            estimate["optimizer"] != states * 4 * n_params
            or abs(measured - estimate["optimizer"]) > 4 * 8
        ):
            fail(
                f"estimate_training_bytes({n_params}, {name!r})['optimizer'] : attendu "
                f"{states * 4 * n_params} (≈ {measured} mesurés), obtenu {estimate['optimizer']}"
            )
        model.zero_grad()
    estimate = m.estimate_training_bytes(1000, "adam")
    expected = {"parameters": 4000, "gradients": 4000, "optimizer": 8000, "total": 16000}
    if estimate != expected:
        fail(f"estimate_training_bytes(1000, 'adam') : attendu {expected}, obtenu {estimate}")
    expect_error(ValueError, lambda: m.estimate_training_bytes(10, "lion"), "optimiseur inconnu")


def test_saved_activations_of_an_mlp(kata):
    m = kata("memory")
    model = mlp()
    x = torch.randn(32, 20)
    got = m.saved_activation_bytes(model, lambda: model(x))
    expected = 32 * 20 * 4 + 32 * 64 * 4  # input of Linear 1 + output of ReLU (shared by Linear 2)
    if got != expected:
        fail(
            f"activations gardées (batch 32) : attendu {expected} octets (l'entrée, puis la sortie "
            f"de la ReLU comptée une fois), obtenu {got}"
        )


def test_activations_grow_with_the_batch_and_vanish_without_grad(kata):
    m = kata("memory")
    model = mlp()
    small = m.saved_activation_bytes(model, lambda: model(torch.randn(16, 20)))
    large = m.saved_activation_bytes(model, lambda: model(torch.randn(64, 20)))
    if large != 4 * small:
        fail(f"activations pour un batch 4 fois plus grand : attendu {4 * small}, obtenu {large}")

    def no_grad_forward():
        with torch.no_grad():
            return model(torch.randn(64, 20))

    if m.saved_activation_bytes(model, no_grad_forward) != 0:
        fail(
            "activations sous torch.no_grad() : attendu 0 (rien n'est gardé), obtenu "
            f"{m.saved_activation_bytes(model, no_grad_forward)}"
        )
