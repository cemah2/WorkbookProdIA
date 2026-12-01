"""P10 · Saving a checkpoint safely when N processes train together (P10.10).

With DDP, all the ranks hold the same model: one file is enough, written by ONE rank (rank
0). It must be written atomically (P08 §3: a temporary file, then a rename), and the other
ranks must WAIT until it is complete before reading it (a barrier). And the model must be
saved without its DDP wrapper, so that a plain model (one process, inference) can load it.

Run the tests (one of them starts real processes; about 10 s):
    python -m pytest modules/P10_entrainer_plusieurs/tests/test_safe_save.py -q
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch import nn


def unwrap(model: nn.Module) -> nn.Module:
    """The model inside a DistributedDataParallel (or DataParallel) wrapper: ``model.module``.

    A model that is not wrapped is returned as it is. Saving ``unwrap(model).state_dict()``
    gives keys like ``0.weight`` instead of ``module.0.weight``.
    """
    raise NotImplementedError("P10.10")


def save_checkpoint(
    state: dict[str, Any], path: str | Path, *, rank: int, barrier: Callable[[], None]
) -> bool:
    """Write ``state`` to ``path`` from rank 0 only, atomically; then every rank waits.

    Rank 0: ``torch.save`` to a temporary file in the SAME folder (``path`` + ``".tmp"``),
    then ``os.replace`` it onto ``path`` (a rename: readers see the old file or the new
    one, never half a file). Every rank, rank 0 included, then calls ``barrier()``
    (``torch.distributed.barrier`` in practice): nobody goes on, and nobody reads the file,
    before rank 0 has finished writing it.

    Returns True on the rank that wrote the file, False on the others.
    """
    raise NotImplementedError("P10.10")


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Read a checkpoint written by ``save_checkpoint`` (``torch.load``, ``weights_only=True``)."""
    raise NotImplementedError("P10.10")
