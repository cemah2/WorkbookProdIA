"""Checkpoints: written atomically by one process, read back safely (P08 §3, P10 §3)."""

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel


def unwrap(model: nn.Module) -> nn.Module:
    """The model under its DistributedDataParallel wrapper (or the model itself)."""
    return model.module if isinstance(model, DistributedDataParallel) else model


def save_checkpoint(
    state: dict[str, Any],
    path: str | Path,
    *,
    is_main: bool = True,
    barrier: Callable[[], None] | None = None,
) -> bool:
    """Write ``state`` to ``path`` atomically, from the main process only.

    - only the process with ``is_main=True`` writes (creating the parent folder if needed): first
      ``torch.save`` into a temporary file
      **of the same folder** (``<name>.tmp``), then ``os.replace`` onto ``path`` (an atomic
      rename: a reader never sees a half-written file, even after a crash);
    - then every process calls ``barrier()`` (when given): nobody goes on before the file exists.

    Returns ``True`` if this process wrote the file.
    """
    path = Path(path)
    wrote = False
    if is_main:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        torch.save(state, tmp)
        os.replace(tmp, path)
        wrote = True
    if barrier is not None:
        barrier()
    return wrote


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Read a checkpoint written by ``save_checkpoint``, without unpickling arbitrary objects.

    ``torch.load(..., weights_only=True)``: only tensors, numbers, strings, lists and dicts are
    accepted (P06: loading a pickle can run code).
    """
    return torch.load(path, map_location=map_location, weights_only=True)
