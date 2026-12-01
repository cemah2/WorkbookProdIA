"""P09 · Gradient accumulation: a big batch's gradient, a small batch's memory (P09.10).

The activations grow with the batch size (P09 §4). When a batch of 256 does not fit in
memory, one can run 8 micro-batches of 32, add up their gradients, then make ONE optimizer
step: same gradient as the batch of 256, eight times fewer activations at a time. The
gradients just have to be weighted correctly.

Run the tests:
    python -m pytest modules/P09_entrainer_vite/tests/test_accumulation.py -q
"""

from collections.abc import Callable

import torch
from torch import nn


def accumulate_gradients(
    model: nn.Module,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    inputs: torch.Tensor,
    targets: torch.Tensor,
    micro_batch_size: int,
) -> float:
    """Leave in each parameter's ``.grad`` the gradient of the loss of the WHOLE batch.

    ``loss_fn(outputs, targets)`` returns the **mean** loss of the examples it is given
    (like ``F.cross_entropy``). The batch ``(inputs, targets)`` of ``N`` examples is cut, in
    order, into micro-batches of ``micro_batch_size`` examples (the last one may be
    smaller); the model never sees more than ``micro_batch_size`` examples at once.

    Steps: set the gradients to zero first (``model.zero_grad()``); then, for each
    micro-batch of ``n`` examples, call ``backward()`` on its mean loss multiplied by
    ``n / N``. The weighted sum of the micro-batch means is the mean over the whole batch,
    so the accumulated gradient equals the gradient of the whole batch, even when the last
    micro-batch is smaller. The optimizer is not called.

    Returns:
        The mean loss over the whole batch (a float).

    Raises:
        ValueError: if ``micro_batch_size < 1`` or the batch is empty.
    """
    raise NotImplementedError("P09.10")


def train_step_accumulated(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    inputs: torch.Tensor,
    targets: torch.Tensor,
    micro_batch_size: int,
) -> float:
    """One optimizer step on the whole batch, computed by micro-batches.

    ``accumulate_gradients`` then ``optimizer.step()``; returns the mean loss of the batch
    (before the step).
    """
    raise NotImplementedError("P09.10")
