"""Contract of save_checkpoint and load_checkpoint (milestone J2)."""

import os
import pickle

import pytest
import torch

import trivision.checkpoint as checkpoint


@pytest.fixture
def journal(monkeypatch):
    """Records torch.save, os.replace and barrier calls, in order."""
    events = []
    real_save, real_replace = torch.save, os.replace

    def save(obj, path, *args, **kwargs):
        events.append(("save", str(path)))
        return real_save(obj, path, *args, **kwargs)

    def replace(src, dst):
        events.append(("replace", str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(torch, "save", save)
    monkeypatch.setattr(os, "replace", replace)
    return events


def test_main_process_writes_atomically_then_waits(tmp_path, journal):
    target = tmp_path / "ckpt" / "last.pt"
    wrote = checkpoint.save_checkpoint({"epoch": 3}, target, is_main=True,
                                       barrier=lambda: journal.append(("barrier",)))  # fmt: skip
    kinds = [event[0] for event in journal]
    assert wrote is True and kinds == ["save", "replace", "barrier"]
    tmp = journal[0][1]
    assert os.path.dirname(tmp) == str(target.parent) and tmp != str(target), (
        "the temporary file must be in the SAME folder (else os.replace is no longer a rename)"
    )
    assert journal[1][1:] == (tmp, str(target))
    assert sorted(p.name for p in target.parent.iterdir()) == ["last.pt"]
    assert checkpoint.load_checkpoint(target) == {"epoch": 3}


def test_other_processes_only_wait(tmp_path, journal):
    wrote = checkpoint.save_checkpoint({"epoch": 3}, tmp_path / "last.pt", is_main=False,
                                       barrier=lambda: journal.append(("barrier",)))  # fmt: skip
    assert wrote is False and journal == [("barrier",)]
    assert not (tmp_path / "last.pt").exists()


class Gadget:  # an arbitrary object: loading it would run pickle's machinery
    pass


def test_load_refuses_arbitrary_objects(tmp_path):
    path = tmp_path / "evil.pt"
    torch.save({"model": Gadget()}, path)
    with pytest.raises(pickle.UnpicklingError):
        checkpoint.load_checkpoint(path)


def test_unwrap_returns_plain_models_as_they_are():
    model = torch.nn.Linear(2, 2)
    assert checkpoint.unwrap(model) is model
