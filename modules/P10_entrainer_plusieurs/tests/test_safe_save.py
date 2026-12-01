"""Tests of P10.10 (katas/safe_save.py): one writer, an atomic file, a barrier, no wrapper.

Oracles: a spy that records the order of the writes, renames and barriers; a plain model
that must load the saved weights; 3 real processes that save then read at once."""

import os
import sys
import tempfile
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))  # p10_dist, next to this file
from p10_dist import run_ranks, save_worker  # noqa: E402


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


@pytest.fixture
def journal(monkeypatch):
    """Record torch.save targets, os.replace calls and barriers, in order."""
    events = []
    real_save, real_replace = torch.save, os.replace

    def save(obj, f, *args, **kwargs):
        events.append(("save", Path(f).name))
        return real_save(obj, f, *args, **kwargs)

    def replace(src, dst):
        events.append(("replace", Path(src).name, Path(dst).name))
        return real_replace(src, dst)

    monkeypatch.setattr(torch, "save", save)
    monkeypatch.setattr(os, "replace", replace)
    return events


def test_rank0_writes_atomically_then_waits(kata, journal, tmp_path):
    m = kata("safe_save")
    wrote = m.save_checkpoint({"epoch": 1}, tmp_path / "ckpt.pt", rank=0,
                              barrier=lambda: journal.append(("barrier",)))  # fmt: skip
    if wrote is not True:
        fail(f"rang 0 : attendu True (il a écrit), obtenu {wrote}")
    kinds = [e[0] for e in journal]
    if kinds != ["save", "replace", "barrier"]:
        fail(f"rang 0, ordre des actions : attendu save, replace, barrier ; obtenu {kinds}")
    if journal[0][1] == "ckpt.pt":
        fail("rang 0 : attendu un torch.save dans un fichier temporaire, obtenu une écriture "
             "directe dans ckpt.pt")  # fmt: skip
    if journal[1][2] != "ckpt.pt" or sorted(os.listdir(tmp_path)) != ["ckpt.pt"]:
        fail(
            f"rang 0 : attendu ckpt.pt seul dans le dossier, obtenu {sorted(os.listdir(tmp_path))}"
        )
    if m.load_checkpoint(tmp_path / "ckpt.pt") != {"epoch": 1}:
        fail("load_checkpoint : attendu {'epoch': 1}")


def test_other_ranks_only_wait(kata, journal, tmp_path):
    m = kata("safe_save")
    wrote = m.save_checkpoint({"epoch": 1}, tmp_path / "ckpt.pt", rank=2,
                              barrier=lambda: journal.append(("barrier",)))  # fmt: skip
    if wrote is not False or [e[0] for e in journal] != ["barrier"] or os.listdir(tmp_path):
        fail(f"rang 2 : attendu aucune écriture, un seul barrier() et False ; obtenu les actions "
             f"{[e[0] for e in journal]}, les fichiers {os.listdir(tmp_path)} et "
             f"{wrote}")  # fmt: skip


def test_three_real_ranks_save_once_and_read_a_plain_state_dict(kata):
    path = kata("safe_save").__file__
    with tempfile.TemporaryDirectory() as folder:
        results = run_ranks(save_worker, 3, path, folder)
    writers = [r for r, res in enumerate(results) if res["wrote"]]
    if writers != [0]:
        fail(f"3 rangs : attendu un seul rang qui écrit, le rang 0, obtenu {writers}")
    plain = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2))
    want = sorted(plain.state_dict())
    for rank, res in enumerate(results):
        if res["keys"] != want:
            fail(f"rang {rank}, clés du modèle relu : attendu {want} (sans « module. »), "
                 f"obtenu {res['keys']}")  # fmt: skip
        if res["files"] != ["ckpt.pt"]:
            fail(f"rang {rank}, fichiers du dossier : attendu ['ckpt.pt'], obtenu {res['files']}")
