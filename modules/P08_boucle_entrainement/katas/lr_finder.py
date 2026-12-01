"""P08 · The learning-rate range test (P08.11).

Too small, the learning rate wastes epochs; too large, the loss explodes. The range test
(L. N. Smith, 2015-2017) finds the useful range in one short run: the learning rate grows
exponentially at every mini-batch, from tiny to huge, and the loss is recorded. It falls
slowly, then fast, then explodes; a good starting learning rate is about ten times smaller
than the one where the smoothed loss is lowest (P08 §4).

Run the tests:
    python -m pytest modules/P08_boucle_entrainement/tests/test_lr_finder.py -q
"""

from collections.abc import Callable, Iterable

import torch
from torch import nn


def lr_schedule(start_lr: float, end_lr: float, num_steps: int) -> list[float]:
    """The learning rates of the test: ``num_steps`` values in geometric progression.

    Value ``i`` is ``start_lr * (end_lr / start_lr) ** (i / (num_steps - 1))``: the first is
    ``start_lr``, the last ``end_lr``, and each is the previous one times the same factor.

    Raises:
        ValueError: unless ``0 < start_lr < end_lr`` and ``num_steps >= 2``.

    Example:
        >>> lr_schedule(1e-3, 1e-1, 3)
        [0.001, 0.01, 0.1]   (up to rounding)
    """
    raise NotImplementedError("P08.11")


def lr_range_test(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    *,
    start_lr: float = 1e-6,
    end_lr: float = 1.0,
    num_steps: int = 100,
    beta: float = 0.98,
    diverge_factor: float = 4.0,
) -> tuple[list[float], list[float]]:
    """Run the range test; return the learning rates tried and the smoothed losses.

    ``optimizer`` is already built on ``model.parameters()``. Step ``i`` (from 0):

    1. set the learning rate of every parameter group of the optimizer to
       ``lr_schedule(start_lr, end_lr, num_steps)[i]``;
    2. take the next ``(inputs, targets)`` from ``batches`` (start again from the beginning
       when it is exhausted: a DataLoader can be iterated several times);
    3. forward pass in training mode, ``loss = loss_fn(model(inputs), targets)``,
       ``zero_grad``, ``backward``, ``step``;
    4. if the raw loss (``loss.item()``) is not finite (NaN or infinite), stop at once,
       without recording this step;
    5. otherwise smooth: ``avg = beta * avg + (1 - beta) * loss`` (``avg`` starts at 0),
       then ``smoothed = avg / (1 - beta ** (i + 1))`` (bias correction: without it the
       first values would be pulled towards 0), and record the learning rate and
       ``smoothed``;
    6. stop if ``smoothed > diverge_factor * best``, where ``best`` is the smallest smoothed
       loss recorded so far, this step included (this last step stays recorded).

    At the end, **whatever happened**, the model's parameters and buffers, its mode
    (train or eval) and the optimizer's state are put back as they were before the call:
    the test must not train the model.

    Returns:
        ``(lrs, losses)``: two lists of the same length, at most ``num_steps``.

    Raises:
        ValueError: as ``lr_schedule``, or if ``batches`` yields nothing.
    """
    raise NotImplementedError("P08.11")


def suggest_lr(lrs: list[float], losses: list[float], divisor: float = 10.0) -> float:
    """Suggest a learning rate: the one of the lowest smoothed loss, divided by ``divisor``.

    At the minimum, the loss is about to explode: the learning rate there is already too
    large for a whole training run. One order of magnitude below (``divisor=10``) is a
    robust choice, often a little conservative (P08 §4).

    Raises:
        ValueError: if the lists have different lengths; if the minimum is among the first
            3 points (the test started too high: lower ``start_lr``); if it is the last point
            (the loss never went up: raise ``end_lr``).
    """
    raise NotImplementedError("P08.11")
