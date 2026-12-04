"""Tests of P11.11 (katas/prune.py): magnitude pruning, global and per layer.

Oracle: torch.nn.utils.prune (global_unstructured and l1_unstructured with L1Unstructured),
applied to a copy of the same model; its masks (weight_mask) must equal yours."""

import copy

import pytest
import torch
from torch import nn
from torch.nn.utils import prune


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def small_cnn(seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Linear(16, 6),
    )  # fmt: skip


LAYERS = ["0.weight", "3.weight", "7.weight"]


def test_prunable_weights(kata):
    model = small_cnn()
    got = kata("prune").prunable_weights(model)
    names = [name for name, _ in got]
    if names != LAYERS:
        fail(f"prunable_weights : attendu les poids des Conv2d et Linear {LAYERS}, obtenu {names}")
    if any(w is not dict(model.named_parameters())[n] for n, w in got):
        fail("prunable_weights : attendu les paramètres du modèle eux-mêmes, pas des copies")


def oracle_masks(model, sparsity, scope):
    clone = copy.deepcopy(model)
    modules = [m for m in clone.modules() if isinstance(m, nn.Conv2d | nn.Linear)]
    if scope == "global":
        prune.global_unstructured([(m, "weight") for m in modules],
                                  pruning_method=prune.L1Unstructured, amount=sparsity)  # fmt: skip
    else:
        for m in modules:
            prune.l1_unstructured(m, "weight", amount=sparsity)
    return [m.weight_mask.bool() for m in modules]


@pytest.mark.parametrize("scope", ["global", "layer"])
@pytest.mark.parametrize("sparsity", [0.0, 0.3, 0.5, 0.9])
def test_masks_like_torch_prune(kata, scope, sparsity):
    model = small_cnn(1)
    before = copy.deepcopy(model.state_dict())
    got = kata("prune").magnitude_masks(model, sparsity, scope=scope)
    if list(got) != LAYERS:
        fail(f"clés des masques : attendu {LAYERS}, obtenu {list(got)}")
    for name, want in zip(LAYERS, oracle_masks(model, sparsity, scope), strict=True):
        mask = got[name]
        if mask.dtype != torch.bool or mask.shape != want.shape:
            fail(f"masque de {name} : attendu un tenseur booléen de forme {tuple(want.shape)}, "
                 f"obtenu {mask.dtype} {tuple(mask.shape)}")  # fmt: skip
        if not torch.equal(mask, want):
            diff = int((mask != want).sum())
            hint = (
                "même nombre de poids gardés, mais pas les mêmes : lesquels as-tu classés ?"
                if int(mask.sum()) == int(want.sum())
                else "le nombre de poids retirés vaut round(sparsity × nombre de poids)"
            )
            fail(f"scope={scope}, sparsity={sparsity}, masque de {name} : attendu "
                 f"{int(want.sum())} poids gardés (ceux de torch.nn.utils.prune), obtenu "
                 f"{int(mask.sum())} ({diff} position(s) différente(s)) ; {hint}")  # fmt: skip
    if any(not torch.equal(v, model.state_dict()[k]) for k, v in before.items()):
        fail("magnitude_masks : attendu un modèle inchangé (seulement des masques)")


def test_apply_masks_and_report(kata):
    m = kata("prune")
    model = small_cnn(2)
    bn_before = model[1].weight.detach().clone()
    masks = m.magnitude_masks(model, 0.75, scope="global")
    m.apply_masks(model, masks)
    total = sum(model.state_dict()[n].numel() for n in LAYERS)
    zeros = sum(int((model.state_dict()[n] == 0).sum()) for n in LAYERS)
    if zeros != round(0.75 * total):
        fail(f"apply_masks avec 75 % : attendu {round(0.75 * total)} poids nuls, obtenu {zeros}")
    if not torch.equal(model[1].weight, bn_before):
        fail("apply_masks : attendu la BatchNorm intacte")
    report = m.sparsity_report(model)
    if list(report) != ["total", *LAYERS]:
        fail(f"sparsity_report : attendu les clés {['total', *LAYERS]}, obtenu {list(report)}")
    if report["total"] != pytest.approx(zeros / total):
        fail(f"sparsity_report total : attendu {zeros / total:.4f}, obtenu {report['total']}")
    for name in LAYERS:
        w = model.state_dict()[name]
        want = float((w == 0).float().mean())
        if report[name] != pytest.approx(want):
            fail(f"sparsity_report[{name}] : attendu {want:.4f}, obtenu {report[name]}")


def test_global_prunes_unevenly(kata):
    m = kata("prune")
    model = small_cnn(3)
    with torch.no_grad():
        model[7].weight.mul_(0.01)  # a layer of tiny weights: global pruning empties it first
    m.apply_masks(model, m.magnitude_masks(model, 0.2, scope="global"))
    report = m.sparsity_report(model)
    if report["7.weight"] != 1.0 or report["0.weight"] > 0.2:
        fail(f"poids de la couche 7 cent fois plus petits, 20 % global : attendu la couche 7 vide "
             f"(1.0) et la couche 0 presque intacte, obtenu {report['7.weight']:.2f} et "
             f"{report['0.weight']:.2f}")  # fmt: skip


def test_bad_arguments(kata, expect_error):
    m = kata("prune")
    model = small_cnn()
    expect_error(ValueError, lambda: m.magnitude_masks(model, 1.0), "sparsity = 1")
    expect_error(ValueError, lambda: m.magnitude_masks(model, -0.1), "sparsity = -0,1")
    expect_error(ValueError, lambda: m.magnitude_masks(model, 0.5, scope="row"), 'scope="row"')
