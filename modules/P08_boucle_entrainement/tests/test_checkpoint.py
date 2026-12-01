"""Tests of P08.8 (modules/P08_boucle_entrainement/katas/checkpoint.py).

Oracle: an uninterrupted run of 4 epochs, compared to the bit with 2 epochs + resume + 2."""

import random

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def data():
    g = torch.Generator().manual_seed(0)
    X = torch.randn(96, 6, generator=g)
    y = (X[:, 0] > 0).long() + (X[:, 1] > 0.5).long()
    return X, y


def build(init_seed: int, loader_seed: int):
    """A small training setup: model with dropout, AdamW, a schedule, a shuffling loader."""
    torch.manual_seed(init_seed)
    model = nn.Sequential(nn.Linear(6, 16), nn.ReLU(), nn.Dropout(0.3), nn.Linear(16, 3))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[3], gamma=0.1)
    generator = torch.Generator().manual_seed(loader_seed)
    loader = DataLoader(TensorDataset(*data()), batch_size=16, shuffle=True, generator=generator)
    return model, optimizer, scheduler, generator, loader


def run_epochs(model, optimizer, scheduler, loader, epochs: int) -> list[float]:
    values = []
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            loss = F.cross_entropy(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            values.append(loss.item())
        scheduler.step()
        values.append(random.random())  # Python's generator, as a data augmentation would use it
    return values


def test_resume_is_identical_to_the_bit(kata, tmp_path):
    m = kata("checkpoint")
    torch.manual_seed(5)
    random.seed(5)
    model, optimizer, scheduler, generator, loader = build(0, 123)
    straight = run_epochs(model, optimizer, scheduler, loader, 4)
    straight_weights = {k: v.clone() for k, v in model.state_dict().items()}

    torch.manual_seed(5)
    random.seed(5)
    model, optimizer, scheduler, generator, loader = build(0, 123)
    first = run_epochs(model, optimizer, scheduler, loader, 2)
    m.save_checkpoint(
        tmp_path / "last.pt",
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=2,
        loader_generator=generator,
        extra={"best_val_loss": 0.5},
    )
    # a new process would start from other random states: simulate it
    torch.manual_seed(999)
    random.seed(999)
    model, optimizer, scheduler, generator, loader = build(42, 7)
    epoch, extra = m.load_checkpoint(
        tmp_path / "last.pt",
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        loader_generator=generator,
    )
    if epoch != 2 or extra != {"best_val_loss": 0.5}:
        fail(
            f"load_checkpoint : attendu (2, {{'best_val_loss': 0.5}}), obtenu ({epoch!r}, "
            f"{extra!r})"
        )
    second = run_epochs(model, optimizer, scheduler, loader, 2)
    resumed = first + second
    for i, (a, b) in enumerate(zip(straight, resumed, strict=True)):
        if a != b:
            fail(
                f"valeur n° {i} (losses et tirages de random, epochs 1 à 4) : attendu {a!r} comme "
                f"sans interruption, obtenu {b!r} ; qu'est-ce qui n'a pas été restauré ?"
            )
    for name, value in model.state_dict().items():
        if not torch.equal(value, straight_weights[name]):
            diff = (value - straight_weights[name]).abs().max().item()
            fail(
                f"poids {name} après la reprise : attendu identiques au bit, obtenu un écart de "
                f"{diff:.3g}"
            )


def test_file_loads_with_weights_only(kata, tmp_path):
    m = kata("checkpoint")
    model, optimizer, scheduler, generator, loader = build(0, 1)
    run_epochs(model, optimizer, scheduler, loader, 1)
    path = tmp_path / "sub" / "ckpt.pt"
    m.save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=1,
        loader_generator=generator,
    )
    try:
        checkpoint = torch.load(path, weights_only=True)
    except Exception as error:  # noqa: BLE001 (any failure is the learner's)
        fail(
            f"torch.load(weights_only=True) : attendu un chargement sans erreur, obtenu "
            f"{type(error).__name__} : {str(error)[:200]}"
        )
    expected = {"model", "optimizer", "scheduler", "epoch", "rng", "extra"}
    if not isinstance(checkpoint, dict) or set(checkpoint) != expected:
        got = sorted(checkpoint) if isinstance(checkpoint, dict) else type(checkpoint).__name__
        fail(f"clés du checkpoint : attendu {sorted(expected)}, obtenu {got}")
    if checkpoint["epoch"] != 1 or checkpoint["extra"] != {}:
        fail(
            f"epoch et extra : attendu 1 et {{}}, obtenu {checkpoint['epoch']!r} et "
            f"{checkpoint['extra']!r}"
        )
    if not {"python", "torch", "loader"} <= set(checkpoint["rng"]):
        fail(
            f"clés de rng : attendu au moins python, torch et loader, obtenu "
            f"{sorted(checkpoint['rng'])}"
        )


def test_rng_states_round_trip(kata):
    m = kata("checkpoint")
    generator = torch.Generator().manual_seed(3)
    states = m.capture_rng_states(generator)
    before = (random.random(), torch.rand(3).tolist(), torch.rand(2, generator=generator).tolist())
    m.restore_rng_states(states, generator)
    after = (random.random(), torch.rand(3).tolist(), torch.rand(2, generator=generator).tolist())
    names = ("random.random()", "torch.rand(3)", "torch.rand(2, generator=g)")
    for name, a, b in zip(names, before, after, strict=True):
        if a != b:
            fail(f"{name} après restore_rng_states : attendu {a}, obtenu {b}")


def test_failed_save_keeps_the_previous_checkpoint(kata, tmp_path, monkeypatch, expect_error):
    m = kata("checkpoint")
    model, optimizer, scheduler, generator, _ = build(0, 1)
    path = tmp_path / "last.pt"
    kwargs = {
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "loader_generator": generator,
    }
    m.save_checkpoint(path, epoch=3, **kwargs)
    real_save = torch.save

    def save_then_crash(obj, f, *args, **kw):
        # half a file, as after a crash in the middle; f is a path or an open file
        if hasattr(f, "write"):
            f.write(b"PK\x03\x04 half written")
        else:
            with open(f, "wb") as handle:
                handle.write(b"PK\x03\x04 half written")
        raise OSError("No space left on device")

    monkeypatch.setattr(torch, "save", save_then_crash)
    expect_error(
        OSError,
        lambda: m.save_checkpoint(path, epoch=4, **kwargs),
        "save_checkpoint quand torch.save échoue",
    )
    monkeypatch.setattr(torch, "save", real_save)
    try:
        epoch = torch.load(path, weights_only=True)["epoch"]
    except Exception as error:  # noqa: BLE001
        fail(
            f"checkpoint précédent après un échec : attendu intact (epoch 3), obtenu un fichier "
            f"illisible ({type(error).__name__})"
        )
    if epoch != 3:
        fail(f"checkpoint après un échec : attendu l'ancien (epoch 3), obtenu epoch {epoch}")
    leftovers = sorted(p.name for p in tmp_path.iterdir() if p.name != "last.pt")
    if leftovers:
        fail(f"fichiers restants après l'échec : attendu aucun, obtenu {leftovers}")
