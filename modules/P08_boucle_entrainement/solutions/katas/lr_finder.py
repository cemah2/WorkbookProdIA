"""P08 · The learning-rate range test (P08.11).

Too small, the learning rate wastes epochs; too large, the loss explodes. The range test
(L. N. Smith, 2015-2017) finds the useful range in one short run: the learning rate grows
exponentially at every mini-batch, from tiny to huge, and the loss is recorded. It falls
slowly, then fast, then explodes; a good starting learning rate is about ten times smaller
than the one where the smoothed loss is lowest (P08 §4).

Run the tests:
    python -m pytest modules/P08_boucle_entrainement/tests/test_lr_finder.py -q
"""

import copy
import math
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
    if not (0 < start_lr < end_lr) or num_steps < 2:
        raise ValueError("need 0 < start_lr < end_lr and num_steps >= 2")
    ratio = end_lr / start_lr
    return [start_lr * ratio ** (i / (num_steps - 1)) for i in range(num_steps)]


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
    lrs_planned = lr_schedule(start_lr, end_lr, num_steps)
    saved_model = copy.deepcopy(model.state_dict())
    saved_optimizer = copy.deepcopy(optimizer.state_dict())
    was_training = model.training

    def endless() -> Iterable[tuple[torch.Tensor, torch.Tensor]]:
        while True:
            empty = True
            for item in batches:
                empty = False
                yield item
            if empty:
                raise ValueError("batches yields nothing")

    lrs: list[float] = []
    losses: list[float] = []
    avg, best = 0.0, math.inf
    model.train()
    try:
        for i, (lr, (inputs, targets)) in enumerate(zip(lrs_planned, endless(), strict=False)):
            for group in optimizer.param_groups:
                group["lr"] = lr
            loss = loss_fn(model(inputs), targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            value = loss.item()
            if not math.isfinite(value):
                break
            avg = beta * avg + (1 - beta) * value
            smoothed = avg / (1 - beta ** (i + 1))
            lrs.append(lr)
            losses.append(smoothed)
            best = min(best, smoothed)
            if smoothed > diverge_factor * best:
                break
    finally:
        model.load_state_dict(saved_model)
        optimizer.load_state_dict(saved_optimizer)
        model.train(was_training)
    return lrs, losses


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
    if len(lrs) != len(losses):
        raise ValueError("lrs and losses must have the same length")
    k_min = min(range(len(losses)), key=losses.__getitem__)
    if k_min < 3:
        raise ValueError("the minimum is among the first 3 points: lower start_lr")
    if k_min == len(losses) - 1:
        raise ValueError("the minimum is the last point: raise end_lr")
    return lrs[k_min] / divisor
