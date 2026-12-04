"""Tests of P11.9 (katas/distill.py): soft targets and the distillation loss.

Oracle: the softmax, the KL divergence and the cross-entropy written in NumPy (float64),
term by term; F.cross_entropy for alpha = 0."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def np_softmax(z, t):
    z = np.asarray(z, dtype=np.float64) / t
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def np_loss(s, t, y, temperature, alpha):
    p, q = np_softmax(t, temperature), np_softmax(s, temperature)
    kl = (p * (np.log(p) - np.log(q))).sum(axis=1).mean()
    ce = -np.log(np_softmax(s, 1.0)[np.arange(len(y)), y]).mean()
    return alpha * temperature**2 * kl + (1 - alpha) * ce


def batch(seed=0, n=5, c=6):
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(n, c, generator=g) * 2
    t = torch.randn(n, c, generator=g) * 3
    y = torch.randint(0, c, (n,), generator=g)
    return s, t, y


@pytest.mark.parametrize("temperature", [1.0, 4.0, 0.5])
def test_soft_targets(kata, temperature):
    s, _, _ = batch()
    got = kata("distill").soft_targets(s, temperature)
    want = np_softmax(s.numpy(), temperature)
    if not isinstance(got, torch.Tensor) or got.shape != s.shape:
        fail(f"soft_targets : attendu un tenseur de forme {tuple(s.shape)}, obtenu {got!r:.60}")
    if not np.allclose(got.double().numpy(), want, atol=1e-6):
        fail(f"soft_targets(T={temperature}), ligne 0 : attendu {np.round(want[0], 4).tolist()}, "
             f"obtenu {[round(v, 4) for v in got[0].tolist()]}")  # fmt: skip


@pytest.mark.parametrize(("temperature", "alpha"), [(4.0, 0.5), (1.0, 0.3), (8.0, 0.9), (2.0, 1.0)])
def test_loss_value(kata, temperature, alpha):
    s, t, y = batch(1)
    got = kata("distill").distillation_loss(s, t, y, temperature=temperature, alpha=alpha)
    want = np_loss(s.numpy(), t.numpy(), y.numpy(), temperature, alpha)
    if not isinstance(got, torch.Tensor) or got.dim() != 0:
        fail(f"distillation_loss : attendu un tenseur à 0 dimension, obtenu {got!r:.60}")
    if abs(float(got) - want) > 1e-4 * max(1.0, abs(want)):
        fail(f"distillation_loss(T={temperature}, alpha={alpha}) : attendu {want:.5f}, "
             f"obtenu {float(got):.5f} (moyenne sur le batch ? facteur T² ? "
             f"sens de la KL ?)")  # fmt: skip


def test_alpha_zero_is_cross_entropy_and_same_logits_cost_nothing(kata):
    m = kata("distill")
    s, t, y = batch(2)
    got = m.distillation_loss(s, t, y, temperature=3.0, alpha=0.0)
    want = F.cross_entropy(s, y)
    if not torch.allclose(got, want, atol=1e-6):
        fail(f"alpha = 0 : attendu l'entropie croisée seule, {float(want):.5f}, "
             f"obtenu {float(got):.5f}")  # fmt: skip
    same = m.distillation_loss(t, t, y, temperature=3.0, alpha=1.0)
    if abs(float(same)) > 1e-6:
        fail(f"élève identique au professeur, alpha = 1 : attendu 0, obtenu {float(same):.3g}")


def test_no_gradient_into_the_teacher(kata):
    s, t, y = batch(3)
    s.requires_grad_(True)
    t.requires_grad_(True)
    kata("distill").distillation_loss(s, t, y).backward()
    if s.grad is None:
        fail("attendu un gradient pour les logits de l'élève, obtenu aucun")
    if t.grad is not None and t.grad.abs().max() > 0:
        fail("attendu aucun gradient vers le professeur (detach), obtenu un gradient non nul")


def test_stable_with_large_logits(kata):
    s = torch.tensor([[1000.0, 0.0, -1000.0], [0.0, 500.0, 0.0]])
    t = torch.tensor([[0.0, 1.0, 2.0], [1.0, 0.0, 0.0]])
    got = kata("distill").distillation_loss(s, t, torch.tensor([0, 1]), temperature=1.0)
    if not torch.isfinite(got):
        fail(f"logits de l'élève de ±1000 : attendu une loss finie, obtenu {float(got)} "
             f"(log(softmax) donne -inf : utilise log_softmax)")  # fmt: skip


def test_t_squared_keeps_the_gradient_scale(kata):
    m = kata("distill")
    norms = []
    for temperature in (10.0, 40.0):
        s, t, y = batch(4)
        s.requires_grad_(True)
        m.distillation_loss(s, t, y, temperature=temperature, alpha=1.0).backward()
        norms.append(float(s.grad.norm()))
    if not 0.8 < norms[1] / norms[0] < 1.25:
        fail(f"norme du gradient de l'élève à T = 10 et T = 40 (alpha = 1) : attendu presque la "
             f"même, obtenu {norms[0]:.4g} et {norms[1]:.4g} (le facteur T² ?)")  # fmt: skip


def test_bad_arguments(kata, expect_error):
    m = kata("distill")
    s, t, y = batch(5)
    expect_error(ValueError, lambda: m.soft_targets(s, 0.0), "soft_targets avec T = 0")
    expect_error(ValueError, lambda: m.distillation_loss(s, t, y, temperature=-1.0), "T = -1")
    expect_error(ValueError, lambda: m.distillation_loss(s, t, y, alpha=1.5), "alpha = 1,5")
    expect_error(ValueError, lambda: m.distillation_loss(s, t[:, :4], y),
                 "logits de formes (5, 6) et (5, 4)")  # fmt: skip
