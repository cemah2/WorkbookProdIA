"""Tests of P10.12 (katas/checkpoint_bug.py): one writer, an atomic file, a barrier, no wrapper.

Oracles: spies on torch.save, os.replace and the barrier (the order of the actions); a
plain model that must load the weights (load_state_dict is strict); 3 real processes."""

import datetime
import os
import sys
import tempfile
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel

sys.path.insert(0, str(Path(__file__).resolve().parent))  # p10_dist, next to this file
from p10_dist import checkpoint_bug_worker, run_ranks  # noqa: E402


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


@pytest.fixture
def ddp_model(tmp_path):
    """A model wrapped in DDP, in a process group of one rank (this process)."""
    store = f"file://{tmp_path / 'store'}"
    dist.init_process_group("gloo", init_method=store, rank=0, world_size=1,
                            timeout=datetime.timedelta(seconds=20))  # fmt: skip
    torch.manual_seed(0)
    model = DistributedDataParallel(nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2)))
    yield model, torch.optim.SGD(model.parameters(), lr=0.1)
    dist.destroy_process_group()


@pytest.fixture
def journal(monkeypatch):
    events = []
    real_save, real_replace = torch.save, os.replace

    def save(obj, f, *args, **kwargs):
        events.append(("save", Path(f).name))
        return real_save(obj, f, *args, **kwargs)

    def replace(src, dst):
        events.append(("replace", Path(dst).name))
        return real_replace(src, dst)

    monkeypatch.setattr(torch, "save", save)
    monkeypatch.setattr(os, "replace", replace)
    return events


def test_rank0_writes_a_plain_state_dict_atomically(kata, ddp_model, journal, tmp_path):
    model, optimizer = ddp_model
    target = tmp_path / "ckpt" / "last.pt"
    target.parent.mkdir()
    kata("checkpoint_bug").end_of_epoch(model, optimizer, 3, target, rank=0,
                                        barrier=lambda: journal.append(("barrier",)))  # fmt: skip
    kinds = [e[0] for e in journal]
    if kinds != ["save", "replace", "barrier"] or journal[0][1] == "last.pt":
        fail(f"rang 0 : attendu une écriture atomique (jamais de fichier à moitié écrit sous "
             f"last.pt) puis l'attente des autres rangs ; obtenu les actions "
             f"{journal}")  # fmt: skip
    state = torch.load(target, weights_only=True)
    plain = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2))
    try:
        plain.load_state_dict(state["model"])
    except RuntimeError as error:
        fail(f"modèle simple qui charge les poids : attendu aucune erreur, obtenu "
             f"{str(error).splitlines()[0]} "
             f"{str(error).splitlines()[1].strip()[:80]}…")  # fmt: skip
    if state["epoch"] != 3 or sorted(os.listdir(target.parent)) != ["last.pt"]:
        fail(f"rang 0 : attendu epoch 3 et last.pt seul, obtenu {state['epoch']} et "
             f"{sorted(os.listdir(target.parent))}")  # fmt: skip


def test_other_ranks_do_not_write_but_wait(kata, ddp_model, journal, tmp_path):
    model, optimizer = ddp_model
    kata("checkpoint_bug").end_of_epoch(model, optimizer, 3, tmp_path / "last.pt", rank=1,
                                        barrier=lambda: journal.append(("barrier",)))  # fmt: skip
    if [e[0] for e in journal] != ["barrier"]:
        fail(
            f"rang 1 : attendu aucune écriture et l'attente du rang 0 ; obtenu les actions "
            f"{journal}"
        )


def test_three_real_ranks(kata):
    path = kata("checkpoint_bug").__file__
    with tempfile.TemporaryDirectory() as folder:
        results = run_ranks(checkpoint_bug_worker, 3, path, folder)
    for rank, res in enumerate(results):
        if res["epoch"] != 7 or res["files"] != ["last.pt"]:
            fail(f"rang {rank} : attendu epoch 7 et last.pt seul dans le dossier, obtenu "
                 f"{res['epoch']} et {res['files']}")  # fmt: skip
