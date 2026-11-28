"""Tests of P07.10 (modules/P07_pytorch_capot/katas/activations.py): forward hooks.

Oracle: the same layers applied by hand, step by step."""

import pytest
import torch
from torch import nn


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def mlp(inplace: bool = False) -> nn.Sequential:
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(4, 6), nn.ReLU(inplace=inplace), nn.Linear(6, 2))


def test_records_chosen_layers(kata):
    Recorder = kata("activations").ActivationRecorder
    model, x = mlp(), torch.randn(5, 4)
    with Recorder(model, ["0", "2"]) as rec:
        model(x)
    if sorted(rec.activations) != ["0", "2"]:
        fail(f"couches enregistrées : attendu ['0', '2'], obtenu {sorted(rec.activations)}")
    expected0 = model[0](x)
    expected2 = model[2](torch.relu(expected0))
    for name, expected in (("0", expected0), ("2", expected2)):
        got = rec.activations[name]
        if got.shape != expected.shape or not torch.allclose(got, expected, atol=1e-6):
            fail(
                f"activation de la couche {name} : attendu forme {tuple(expected.shape)} et les "
                f"valeurs de la couche, obtenu forme {tuple(got.shape)}"
            )


def test_enter_returns_the_recorder(kata):
    Recorder = kata("activations").ActivationRecorder
    model = mlp()
    recorder = Recorder(model, ["0"])
    with recorder as rec:
        pass
    if rec is not recorder:
        fail(f"valeur de `with ... as rec` : attendu le recorder lui-même, obtenu {rec!r}")


def test_default_is_every_leaf_module(kata):
    Recorder = kata("activations").ActivationRecorder
    model = nn.Sequential(nn.Linear(3, 3), nn.Sequential(nn.ReLU(), nn.Linear(3, 1)))
    with Recorder(model) as rec:
        model(torch.randn(2, 3))
    expected = ["0", "1.0", "1.1"]
    if sorted(rec.activations) != expected:
        fail(
            f"couches enregistrées par défaut : attendu les feuilles {expected}, obtenu "
            f"{sorted(rec.activations)}"
        )


def test_records_are_detached_and_safe_from_inplace_ops(kata):
    Recorder = kata("activations").ActivationRecorder
    model, x = mlp(inplace=True), torch.randn(5, 4)
    with Recorder(model, ["0"]) as rec:
        model(x)
    got = rec.activations["0"]
    if got.requires_grad or got.grad_fn is not None:
        fail(
            "activation enregistrée : attendu détachée du graphe (pas de grad_fn), obtenu un "
            "tenseur relié au graphe"
        )
    expected = model[0](x)
    if not torch.allclose(got, expected, atol=1e-6):
        n_zero = int((got == 0).sum())
        fail(
            f"activation de la Linear suivie d'un ReLU(inplace=True) : attendu ses valeurs "
            f"d'origine (dont des négatives), obtenu {n_zero} zéros : le ReLU en place a "
            "modifié ce que tu avais gardé"
        )


def test_hooks_are_removed_on_exit_even_after_an_error(kata):
    Recorder = kata("activations").ActivationRecorder
    model = mlp()
    with Recorder(model, ["0", "1"]):
        if not model[0]._forward_hooks:
            fail("pendant le bloc with : attendu un hook sur la couche 0, obtenu aucun")
    if model[0]._forward_hooks or model[1]._forward_hooks:
        fail("après le bloc with : attendu aucun hook restant, obtenu des hooks encore actifs")
    try:
        with Recorder(model, ["0"]):
            raise ZeroDivisionError("an error inside the block")
    except ZeroDivisionError:
        pass
    else:
        fail(
            "exception levée dans le bloc with : attendu qu'elle se propage hors du bloc, "
            "obtenu aucune exception (__exit__ ne doit pas rendre True)"
        )
    if model[0]._forward_hooks:
        fail(
            "après une exception dans le bloc : attendu les hooks retirés, obtenu des hooks "
            "encore actifs"
        )


def test_a_new_forward_replaces_the_record(kata):
    Recorder = kata("activations").ActivationRecorder
    model = mlp()
    with Recorder(model, ["2"]) as rec:
        model(torch.randn(5, 4))
        model(torch.randn(3, 4))
    if rec.activations["2"].shape[0] != 3:
        fail(
            f"après deux passes (5 puis 3 exemples) : attendu la dernière (3 lignes), obtenu "
            f"{rec.activations['2'].shape[0]} lignes"
        )


def test_unknown_layer_name(kata):
    Recorder = kata("activations").ActivationRecorder
    model = mlp()
    try:
        Recorder(model, ["0", "fc9"])
    except KeyError:
        pass
    else:
        fail("couche inconnue « fc9 » : attendu KeyError, obtenu aucune erreur")
    if model[0]._forward_hooks:
        fail("couche inconnue : attendu aucun hook enregistré, obtenu un hook sur la couche 0")


def test_stats(kata):
    Recorder = kata("activations").ActivationRecorder
    model = mlp()
    x = torch.randn(64, 4)
    with Recorder(model, ["1"]) as rec:
        model(x)
    stats = rec.stats()
    act = torch.relu(model[0](x))
    expected = {
        "mean": act.mean().item(),
        "std": act.std().item(),
        "zero_fraction": (act == 0).float().mean().item(),
    }
    got = stats.get("1", {})
    for key, value in expected.items():
        if key not in got or abs(got[key] - value) > 1e-5:
            fail(f"stats()['1']['{key}'] : attendu {value:.5f}, obtenu {got.get(key)}")
