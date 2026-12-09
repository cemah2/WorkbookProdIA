"""Tests of P15.7 and P15.8 (katas/tricks.py): label smoothing and mixup.

Oracles: ``F.cross_entropy(..., label_smoothing=ε)`` of PyTorch 2.11 (with class indices and
with probability targets); ``torchvision.transforms.v2.MixUp`` (which pairs example i with
example i - 1: the permutation ``roll(1)``); NumPy's Beta and permutation for the sampling."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torchvision.transforms import v2


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def logits_and_targets(seed=0, n=16, k=7, scale=3.0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, k, generator=g) * scale, torch.randint(0, k, (n,), generator=g)


# ---------------------------------------------------------------- P15.7 · label smoothing


def test_smooth_targets_values(kata):
    got = kata("tricks").smooth_targets(torch.tensor([2, 0]), 4, 0.1)
    want = torch.tensor([[0.025, 0.025, 0.925, 0.025], [0.925, 0.025, 0.025, 0.025]])
    if tuple(got.shape) != (2, 4) or not torch.allclose(got.float(), want, atol=1e-6):
        shown = [[round(v, 4) for v in row] for row in got.tolist()]
        fail(f"smooth_targets([2, 0], 4, 0.1) : attendu {want.tolist()}, obtenu {shown}")
    if got.dtype != torch.float32:
        fail(f"smooth_targets : attendu des float32, obtenu {got.dtype}")


def test_smooth_targets_rows_sum_to_one_and_epsilon_zero(kata):
    tricks = kata("tricks")
    y = torch.randint(0, 10, (50,), generator=torch.Generator().manual_seed(1))
    q = tricks.smooth_targets(y, 10, 0.3)
    sums = q.sum(1)
    if not torch.allclose(sums, torch.ones(50), atol=1e-6):
        fail(
            f"smooth_targets : attendu des lignes de somme 1, obtenu des sommes entre "
            f"{sums.min().item():.4f} et {sums.max().item():.4f}"
        )
    one_hot = tricks.smooth_targets(y, 10, 0.0)
    if not torch.equal(one_hot, F.one_hot(y, 10).float()):
        fail(
            "smooth_targets avec epsilon = 0 : attendu les vecteurs one-hot, obtenu "
            f"{[round(v, 4) for v in one_hot[0].tolist()]} pour la première ligne "
            f"(classe {int(y[0])})"
        )


def test_smooth_targets_matches_pytorch_soft_targets(kata):
    z, y = logits_and_targets(2, k=5)
    q = kata("tricks").smooth_targets(y, 5, 0.2)
    got = F.cross_entropy(z, q)
    want = F.cross_entropy(z, y, label_smoothing=0.2)
    if not torch.allclose(got, want, atol=1e-6):
        fail(
            f"cross-entropy contre smooth_targets(y, 5, 0.2) : attendu {want.item():.6f} "
            f"(PyTorch, label_smoothing=0.2), obtenu {got.item():.6f}"
        )


@pytest.mark.parametrize("epsilon", [0.0, 0.1, 0.5, 1.0])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_smoothing_loss_matches_pytorch(kata, epsilon, reduction):
    z, y = logits_and_targets(3)
    got = kata("tricks").label_smoothing_cross_entropy(z, y, epsilon, reduction=reduction)
    want = F.cross_entropy(z, y, label_smoothing=epsilon, reduction=reduction)
    if got.shape != want.shape or not torch.allclose(got, want, atol=1e-5, rtol=1e-6):
        fail(
            f"label smoothing ε = {epsilon}, reduction {reduction!r} : attendu "
            f"{want.flatten()[:4].tolist()} (PyTorch), obtenu {got.flatten()[:4].tolist()}"
        )


def test_smoothing_loss_gradient_matches_pytorch(kata):
    z, y = logits_and_targets(4)
    z1, z2 = z.clone().requires_grad_(), z.clone().requires_grad_()
    kata("tricks").label_smoothing_cross_entropy(z1, y, 0.1).backward()
    F.cross_entropy(z2, y, label_smoothing=0.1).backward()
    if z1.grad is None or not torch.allclose(z1.grad, z2.grad, atol=1e-6):
        fail(
            "gradient par rapport aux logits : attendu celui de PyTorch, obtenu "
            f"{None if z1.grad is None else z1.grad[0, :3].tolist()} "
            f"au lieu de {z2.grad[0, :3].tolist()}"
        )


def test_smoothing_loss_ignore_index(kata):
    z, y = logits_and_targets(5, n=8)
    y[[1, 4]] = -100
    tricks = kata("tricks")
    for reduction in ("mean", "sum", "none"):
        got = tricks.label_smoothing_cross_entropy(z, y, 0.2, reduction=reduction)
        want = F.cross_entropy(z, y, label_smoothing=0.2, reduction=reduction)
        if got.shape != want.shape or not torch.allclose(got, want, atol=1e-5):
            fail(
                f"deux lignes à ignore_index = -100, reduction {reduction!r} : attendu "
                f"{want.flatten()[:5].tolist()}, obtenu {got.flatten()[:5].tolist()} "
                "(une ligne ignorée ne compte ni dans la somme ni dans le nombre de lignes)"
            )
    custom = y.clone()
    custom[[1, 4]] = 3
    custom[[2]] = 255
    got = tricks.label_smoothing_cross_entropy(z, custom, 0.1, ignore_index=255)
    want = F.cross_entropy(z, custom, label_smoothing=0.1, ignore_index=255)
    if not torch.allclose(got, want, atol=1e-5):
        fail(f"ignore_index = 255 : attendu {want.item():.6f}, obtenu {got.item():.6f}")


def test_smoothing_loss_is_stable_with_huge_logits(kata):
    z = torch.tensor([[1000.0, -1000.0, 0.0], [-1000.0, 1000.0, 500.0]])
    y = torch.tensor([0, 2])
    got = kata("tricks").label_smoothing_cross_entropy(z, y, 0.1)
    want = F.cross_entropy(z, y, label_smoothing=0.1)
    if not torch.isfinite(got) or not torch.allclose(got, want, rtol=1e-5):
        fail(
            f"logits de ±1000 : attendu {want.item():.3f} (fini), obtenu {got.item()} "
            "(un softmax puis un log déborde : il faut un log-softmax stable)"
        )


def test_smoothing_loss_does_not_call_pytorch(kata, monkeypatch):
    z, y = logits_and_targets(9)

    def forbidden(*args, **kwargs):
        raise AssertionError("F.cross_entropy called")

    tricks = kata("tricks")
    monkeypatch.setattr(F, "cross_entropy", forbidden)
    try:
        tricks.label_smoothing_cross_entropy(z, y, 0.1)
    except AssertionError:
        fail(
            "label_smoothing_cross_entropy : attendu un calcul écrit par toi (log_softmax, puis "
            "la formule de la docstring), obtenu un appel à F.cross_entropy (ou à "
            "nn.CrossEntropyLoss), que le contrat interdit"
        )


@pytest.mark.parametrize(
    "bad",
    [
        ("epsilon = 1.5", lambda t, z, y: t.label_smoothing_cross_entropy(z, y, 1.5)),
        ("reduction = 'avg'", lambda t, z, y: t.label_smoothing_cross_entropy(z, y, 0.1, "avg")),
        (
            "une cible = 7 avec K = 7",
            lambda t, z, y: t.label_smoothing_cross_entropy(z, y.clamp(max=0) + 7),
        ),
        ("des logits 1-D", lambda t, z, y: t.label_smoothing_cross_entropy(z[0], y[:1])),
        (
            "smooth_targets avec une cible = 4 et K = 4",
            lambda t, z, y: t.smooth_targets(torch.tensor([4]), 4, 0.1),
        ),
    ],
    ids=lambda bad: bad[0],
)
def test_label_smoothing_rejects_bad_inputs(kata, expect_error, bad):
    name, call = bad
    z, y = logits_and_targets(6)
    tricks = kata("tricks")
    expect_error(ValueError, lambda: call(tricks, z, y), name)


# ---------------------------------------------------------------- P15.8 · mixup


def test_sample_mixup_follows_the_contract(kata):
    lam, index = kata("tricks").sample_mixup(32, 0.2, np.random.default_rng(7))
    oracle = np.random.default_rng(7)
    want_lam = oracle.beta(0.2, 0.2)
    want_index = oracle.permutation(32)
    if not isinstance(lam, float) or abs(lam - want_lam) > 1e-12:
        fail(
            f"sample_mixup(32, 0.2, rng de graine 7) : attendu lam = {want_lam:.6f} (un float, "
            f"tiré en premier), obtenu {lam!r}"
        )
    if not isinstance(index, torch.Tensor) or index.dtype != torch.int64:
        fail(
            f"sample_mixup : attendu index en tenseur int64, obtenu {type(index).__name__} "
            f"{getattr(index, 'dtype', '')}"
        )
    if index.tolist() != want_index.tolist():
        fail(
            f"sample_mixup : attendu index = rng.permutation(32) tiré après lam, obtenu "
            f"{index.tolist()[:8]}…"
        )


def test_sample_mixup_distribution(kata):
    sample = kata("tricks").sample_mixup
    rng = np.random.default_rng(0)
    lams = np.array([sample(4, 0.2, rng)[0] for _ in range(4000)])
    mean, var = lams.mean(), lams.var()
    want_var = 1 / (4 * (2 * 0.2 + 1))  # variance of Beta(α, α) = 1 / (4(2α + 1))
    if abs(mean - 0.5) > 0.03 or abs(var - want_var) > 0.02 or lams.min() < 0 or lams.max() > 1:
        fail(
            f"4000 tirages avec alpha = 0.2 : attendu une moyenne ≈ 0.5 et une variance ≈ "
            f"{want_var:.3f} (loi Beta(0.2, 0.2), en U), obtenu {mean:.3f} et {var:.3f}"
        )


def test_sample_mixup_alpha_zero_means_no_mixup(kata):
    rng = np.random.default_rng(3)
    lam, index = kata("tricks").sample_mixup(5, 0.0, rng)
    if lam != 1.0 or index.tolist() != [0, 1, 2, 3, 4]:
        fail(
            "sample_mixup(5, alpha=0) : attendu (1.0, [0, 1, 2, 3, 4]), "
            f"obtenu ({lam}, {index.tolist()})"
        )
    if rng.random() != np.random.default_rng(3).random():
        fail(
            "sample_mixup avec alpha = 0 : attendu un générateur intact, obtenu un générateur "
            "qui a servi"
        )


def test_mix_matches_torchvision_mixup(kata):
    torch.manual_seed(0)
    x = torch.rand(6, 3, 8, 8)
    y = torch.tensor([0, 1, 2, 3, 4, 5])
    mixed_tv, soft_tv = v2.MixUp(alpha=0.4, num_classes=6)(x.clone(), y.clone())
    lam = soft_tv[0, 0].item()  # example 0 has label 0, mixed with example 5 (label 5)
    index = torch.arange(6).roll(1)  # torchvision pairs i with i - 1
    mixed, y_a, y_b = kata("tricks").mix(x.clone(), y, lam, index)
    if not torch.allclose(mixed, mixed_tv, atol=1e-6):
        err = (mixed - mixed_tv).abs().max().item()
        fail(
            f"mix avec lam = {lam:.4f} et index = roll(1) : attendu les images de "
            f"torchvision v2.MixUp, obtenu un écart max de {err:.3g}"
        )
    soft = lam * F.one_hot(y_a, 6) + (1 - lam) * F.one_hot(y_b, 6)
    if not torch.allclose(soft.float(), soft_tv, atol=1e-6):
        fail(
            f"mix : attendu y_a = y et y_b = y[index] (étiquettes de torchvision "
            f"{soft_tv[1].tolist()}), obtenu y_a = {y_a.tolist()}, y_b = {y_b.tolist()}"
        )


def test_mix_extremes_and_does_not_modify_input(kata):
    mix = kata("tricks").mix
    x = torch.randn(4, 5)
    y = torch.tensor([3, 1, 0, 2])
    index = torch.tensor([2, 0, 3, 1])
    before = x.clone()
    one, _, _ = mix(x, y, 1.0, index)
    zero, y_a, y_b = mix(x, y, 0.0, index)
    if not torch.equal(x, before):
        fail("mix : attendu x inchangé, obtenu un x modifié en place")
    if not torch.allclose(one, x) or not torch.allclose(zero, x[index]):
        err1 = (one - x).abs().max().item()
        err0 = (zero - x[index]).abs().max().item()
        fail(
            "mix : attendu x pour lam = 1 et x[index] pour lam = 0, obtenu des écarts max de "
            f"{err1:.3g} et {err0:.3g} (le poids lam va-t-il bien à x, et 1 - lam à x[index] ?)"
        )
    if y_b.tolist() != [0, 3, 2, 1] or y_a.tolist() != [3, 1, 0, 2]:
        fail(
            "mix : attendu y_a = [3, 1, 0, 2] et y_b = [0, 3, 2, 1], "
            f"obtenu {y_a.tolist()} et {y_b.tolist()}"
        )


@pytest.mark.parametrize("epsilon", [0.0, 0.1])
def test_mixup_loss_equals_soft_target_cross_entropy(kata, epsilon):
    z, y_a = logits_and_targets(8, n=10, k=4)
    y_b = y_a.roll(3)
    lam = 0.37
    got = kata("tricks").mixup_loss(z, y_a, y_b, lam, epsilon)
    soft = lam * F.one_hot(y_a, 4).float() + (1 - lam) * F.one_hot(y_b, 4).float()
    want = F.cross_entropy(z, soft, label_smoothing=epsilon)
    if not torch.allclose(got, want, atol=1e-6):
        fail(
            f"mixup_loss (lam = 0.37, ε = {epsilon}) : attendu {want.item():.6f} (cross-entropy "
            f"contre la cible mélangée), obtenu {got.item():.6f}"
        )


@pytest.mark.parametrize(
    "bad",
    [
        (
            "sample_mixup avec alpha = -1",
            lambda t: t.sample_mixup(4, -1.0, np.random.default_rng(0)),
        ),
        (
            "mix avec lam = 1.2",
            lambda t: t.mix(
                torch.zeros(2, 3), torch.zeros(2, dtype=torch.long), 1.2, torch.arange(2)
            ),
        ),
        (
            "mix sur des images uint8",
            lambda t: t.mix(
                torch.zeros(2, 3, dtype=torch.uint8),
                torch.zeros(2, dtype=torch.long),
                0.5,
                torch.arange(2),
            ),
        ),
        (
            "mix avec un index de longueur 3 pour 2 images",
            lambda t: t.mix(
                torch.zeros(2, 3), torch.zeros(2, dtype=torch.long), 0.5, torch.arange(3)
            ),
        ),
    ],
    ids=lambda bad: bad[0],
)
def test_mixup_rejects_bad_inputs(kata, expect_error, bad):
    name, call = bad
    tricks = kata("tricks")
    expect_error(ValueError, lambda: call(tricks), name)
