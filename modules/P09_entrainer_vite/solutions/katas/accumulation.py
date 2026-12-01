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
    n_total = len(inputs)
    if micro_batch_size < 1 or n_total == 0:
        raise ValueError("need micro_batch_size >= 1 and a non-empty batch")
    model.zero_grad()
    total = 0.0  # becomes a tensor on the model's device at the first micro-batch
    for start in range(0, n_total, micro_batch_size):
        x = inputs[start : start + micro_batch_size]
        y = targets[start : start + micro_batch_size]
        weight = len(x) / n_total
        loss = loss_fn(model(x), y) * weight  # its share of the whole batch's mean
        loss.backward()  # adds to .grad
        total = total + loss.detach()  # no .item() here: one hidden sync per micro-batch on a GPU
    return float(total)  # one sync, at the end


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
    loss = accumulate_gradients(model, loss_fn, inputs, targets, micro_batch_size)
    optimizer.step()
    return loss
