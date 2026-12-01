"""P08 · The "overfits one batch" check (P08.10).

A model that cannot learn by heart ONE small batch will learn nothing from the data set:
something is broken in the model, the loss or the optimization (P08 §4). This check takes a
few seconds and runs before any long training, and as a test in the CI (P08 §5).

Run the tests:
    python -m pytest modules/P08_boucle_entrainement/tests/test_overfit_check.py -q
"""

import copy
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn


def overfit_one_batch(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    *,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = F.cross_entropy,
    lr: float = 1e-2,
    max_steps: int = 300,
    target_loss: float = 0.05,
) -> tuple[bool, list[float]]:
    """Try to drive the loss of ONE batch close to 0; tell whether it worked.

    Works on a **copy** of the model (``copy.deepcopy``): the caller's model, its
    parameters, its buffers and its mode are unchanged. The copy is put in training mode
    and trained with ``torch.optim.Adam(trainable parameters, lr=lr)`` on the same
    ``(inputs, targets)`` at every step: forward pass, ``loss_fn(outputs, targets)``,
    ``zero_grad``, ``backward``, ``step``.

    Returns:
        ``(success, losses)``: ``losses`` lists the loss of each step (floats, measured
        before the step's update). The function stops at the first step whose loss is below
        ``target_loss`` (then ``success`` is True and that loss is the last of the list), or
        after ``max_steps`` steps (``success`` is False and the list has ``max_steps`` values).

    Raises:
        ValueError: if the model has no trainable parameter (``requires_grad`` False
            everywhere): nothing can learn, say it clearly rather than return False.
    """
    trial = copy.deepcopy(model)
    trial.train()
    parameters = [p for p in trial.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("the model has no trainable parameter: check requires_grad")
    optimizer = torch.optim.Adam(parameters, lr=lr)
    losses: list[float] = []
    for _ in range(max_steps):
        loss = loss_fn(trial(inputs), targets)
        losses.append(loss.item())
        if losses[-1] < target_loss:
            return True, losses
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return False, losses
