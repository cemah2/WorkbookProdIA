"""P10 · The checkpoint that every rank writes (P10.12, debugging).

``end_of_epoch`` is called by EVERY rank of a DDP training at the end of each epoch.
On one GPU it worked. With 4 ranks, the team reports three problems: once in a while
the file is unreadable after a crash (``RuntimeError: PytorchStreamReader failed reading
zip archive``); rank 3 sometimes starts the next epoch while the file is still being
written; and the inference service, which loads the weights into a plain model (no DDP),
fails with ``Missing key(s) in state_dict: "0.weight", …`` and ``Unexpected key(s) in
state_dict: "module.0.weight", …``. Fix YOUR copy
(mon_travail/P10_entrainer_plusieurs/katas/checkpoint_bug.py), then run:

    python -m pytest modules/P10_entrainer_plusieurs/tests/test_checkpoint_bug.py -q
"""

from collections.abc import Callable
from pathlib import Path

import torch
from torch import nn


def end_of_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    path: str | Path,
    *,
    rank: int,
    barrier: Callable[[], None],
) -> None:
    """Save ``{"model": …, "optimizer": …, "epoch": epoch}`` to ``path``; called by every rank.

    ``model`` may be wrapped in DistributedDataParallel; ``barrier`` is
    ``torch.distributed.barrier`` in practice. The contract: exactly ONE rank (rank 0)
    writes; ``path`` never holds a half-written file; the saved model weights load into a
    plain model (keys without ``module.``); and no rank returns before the file is complete.
    """
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch}
    torch.save(state, path)
