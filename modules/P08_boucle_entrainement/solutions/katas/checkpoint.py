"""P08 · A complete checkpoint, and a resume identical to the bit (P08.8).

A training run of several hours stops: power cut, preempted cloud machine, a bug at epoch 7.
Restarting from scratch wastes the hours; restarting from the weights alone gives another
training (Adam restarts with empty moments, the schedule restarts at its first value, the
mini-batches come in another order). A complete checkpoint holds everything the rest of the
run depends on, so that "2 epochs, stop, resume, 2 epochs" gives EXACTLY the weights of
"4 epochs" (on the same machine).

Run the tests:
    python -m pytest modules/P08_boucle_entrainement/tests/test_checkpoint.py -q
"""

import os
import random
from pathlib import Path
from typing import Any

import torch
from torch import nn


def capture_rng_states(loader_generator: torch.Generator) -> dict[str, Any]:
    """Return the state of every random generator the training uses.

    Keys and values:
        * ``"python"``: ``random.getstate()`` (Python's own generator);
        * ``"torch"``: ``torch.get_rng_state()`` (PyTorch's global CPU generator: weight
          initialization, dropout...);
        * ``"loader"``: ``loader_generator.get_state()`` (the generator given to the
          DataLoader, which decides the order of the mini-batches);
        * ``"cuda"``: ``torch.cuda.get_rng_state_all()``, **only** if
          ``torch.cuda.is_available()``.

    Every value can be saved by ``torch.save`` and read back by
    ``torch.load(..., weights_only=True)``.
    """
    states: dict[str, Any] = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "loader": loader_generator.get_state(),
    }
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    return states


def restore_rng_states(states: dict[str, Any], loader_generator: torch.Generator) -> None:
    """Put every generator back in the state captured by ``capture_rng_states``.

    After the call, the generators produce the same numbers as just after the capture.
    The ``"cuda"`` key is restored only if present and if CUDA is available.
    """
    random.setstate(states["python"])
    torch.set_rng_state(states["torch"])
    loader_generator.set_state(states["loader"])
    if "cuda" in states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["cuda"])


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    loader_generator: torch.Generator,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save a complete checkpoint at the end of epoch ``epoch``, atomically.

    The file is a dict with the keys ``"model"``, ``"optimizer"``, ``"scheduler"`` (their
    ``state_dict()``), ``"epoch"`` (int), ``"rng"`` (``capture_rng_states(loader_generator)``)
    and ``"extra"`` (``extra``, or ``{}``: small values such as the best validation loss or
    the early-stopping counter). It must load with ``torch.load(path, weights_only=True)``.

    **Atomic** write: save with ``torch.save`` into a temporary file in the same folder
    (``path.with_name(path.name + ".tmp")``), then rename it to ``path`` with
    ``os.replace``. If saving fails, the previous file at ``path`` stays intact, the
    temporary file is removed, and the exception propagates. The folder of ``path`` is
    created if needed.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "rng": capture_rng_states(loader_generator),
        "extra": dict(extra or {}),
    }
    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(checkpoint, tmp)
        os.replace(tmp, path)  # atomic on the same file system: old file or new file, never half
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    loader_generator: torch.Generator,
) -> tuple[int, dict[str, Any]]:
    """Restore a checkpoint written by ``save_checkpoint`` into freshly built objects.

    ``model``, ``optimizer`` and ``scheduler`` must be built exactly as for the original run
    (same architecture, same optimizer class and hyperparameters, the scheduler attached to
    this optimizer). Reads the file with ``torch.load(path, map_location="cpu",
    weights_only=True)``, loads the three ``state_dict`` and restores the random generators.

    Returns:
        ``(epoch, extra)``: the epoch at the end of which the checkpoint was saved (resume at
        ``epoch + 1``) and the ``extra`` dict.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    restore_rng_states(checkpoint["rng"], loader_generator)
    return checkpoint["epoch"], checkpoint["extra"]
