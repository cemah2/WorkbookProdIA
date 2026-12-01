"""P10 · DDP on N ranks = one big batch: the equivalence, and what breaks it (P10.9).

DistributedDataParallel (DDP) runs one copy of the model per rank. Each copy computes the
gradient of the MEAN loss of ITS part of the batch; an all-reduce then replaces every
gradient by the MEAN over the ranks; every copy makes the same optimizer step, so the
copies stay identical. This kata simulates it in one process, with a list of copies, to
see when it equals training on the whole batch, and how to adapt the learning rate.

Run the tests (two of them compare with a real DDP in 2, then 4 processes; about 10 s):
    python -m pytest modules/P10_entrainer_plusieurs/tests/test_equivalence.py -q
"""

import math
from collections.abc import Callable, Sequence

import torch
from torch import nn


def simulated_ddp_step(
    replicas: Sequence[nn.Module],
    optimizers: Sequence[torch.optim.Optimizer],
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> float:
    """One training step of DDP on ``N = len(replicas)`` ranks, simulated in one process.

    ``replicas[r]`` is rank r's copy of the model (identical at the start), ``optimizers[r]``
    its optimizer. The global batch ``(inputs, targets)`` is cut into ``N`` consecutive
    shards with ``torch.tensor_split(…, N)`` (sizes differ by at most one). For each rank:
    zero its gradients, compute ``loss_fn`` (a MEAN over the shard's examples) on its
    shard, ``backward()``. Then, for each parameter, replace the gradient of EVERY replica
    by the mean of the replicas' gradients (what DDP's all-reduce does: a plain mean over
    the ranks, whatever their shard sizes), and make each optimizer step.

    Returns the mean of the N shard losses (a float), the loss DDP would log.
    Raises:
        ValueError: if the batch has fewer examples than replicas, or if the numbers of
            replicas and optimizers differ.
    """
    n = len(replicas)
    if n != len(optimizers) or len(inputs) < n:
        raise ValueError("need one optimizer per replica and at least one example per replica")
    losses = []
    for model, optimizer, x, y in zip(
        replicas,
        optimizers,
        torch.tensor_split(inputs, n),
        torch.tensor_split(targets, n),
        strict=True,
    ):
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        losses.append(loss.detach())
    with torch.no_grad():  # the all-reduce: every replica gets the mean gradient
        for parameters in zip(*(model.parameters() for model in replicas), strict=True):
            mean = torch.stack([p.grad for p in parameters]).mean(dim=0)
            for p in parameters:
                p.grad.copy_(mean)
    for optimizer in optimizers:
        optimizer.step()
    return torch.stack(losses).mean().item()


def scaled_learning_rate(
    base_lr: float, base_batch: int, global_batch: int, rule: str = "linear"
) -> float:
    """The learning rate for ``global_batch`` examples per step, tuned at ``base_batch``.

    ``"linear"`` (Goyal et al., 2017, for SGD): ``base_lr * global_batch / base_batch``.
    ``"sqrt"`` (often used with Adam): ``base_lr * sqrt(global_batch / base_batch)``.
    ``"none"``: ``base_lr`` unchanged.

    Raises:
        ValueError: for another rule, or a batch size below 1.
    """
    if base_batch < 1 or global_batch < 1:
        raise ValueError("batch sizes must be >= 1")
    ratio = global_batch / base_batch
    if rule == "linear":
        return base_lr * ratio
    if rule == "sqrt":
        return base_lr * math.sqrt(ratio)
    if rule == "none":
        return base_lr
    raise ValueError(f"unknown rule {rule!r}; expected 'linear', 'sqrt' or 'none'")
