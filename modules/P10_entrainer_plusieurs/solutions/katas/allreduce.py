"""P10 · All-reduce: the collective operation behind data-parallel training (P10.7).

Each process (a *rank*) holds its own gradients. After an all-reduce, every rank holds the
same result, here the MEAN over the ranks. Two parts:

1. ``all_reduce_mean`` and ``average_gradients``: with ``torch.distributed`` (the gloo
   backend on CPU), what DistributedDataParallel does for you after ``backward()``.
2. ``ring_all_reduce``: the same operation simulated with NumPy, step by step, as the ring
   algorithm of NCCL and gloo does it, to count what each rank sends.

Run the tests (they start real processes; about 15 s):
    python -m pytest modules/P10_entrainer_plusieurs/tests/test_allreduce.py -q
"""

from collections.abc import Sequence

import numpy as np
import torch
import torch.distributed as dist
from torch import nn


def all_reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
    """Replace ``tensor``, on every rank, by its mean over all the ranks; return it.

    The default process group must be initialized (``dist.init_process_group``). Use one
    ``dist.all_reduce`` (whose default operation is a SUM, in place), then divide by the
    number of ranks (``dist.get_world_size()``). Every rank must call this function (a
    collective operation waits for all of them). Example, 2 ranks: rank 0 holds
    ``tensor([1., 2.])``, rank 1 ``tensor([3., 6.])``; afterwards both hold ``tensor([2., 4.])``.
    """
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)  # every rank now holds the sum
    tensor /= dist.get_world_size()
    return tensor


def average_gradients(model: nn.Module) -> None:
    """After ``backward()`` on each rank, make every ``.grad`` the mean over the ranks.

    Parameters without a gradient (``p.grad is None``) are skipped. This is what
    DistributedDataParallel does (in buckets, during the backward pass); here one
    ``all_reduce_mean`` per parameter is enough.
    """
    for parameter in model.parameters():
        if parameter.grad is not None:
            all_reduce_mean(parameter.grad)


def ring_all_reduce(arrays: Sequence[np.ndarray]) -> tuple[list[np.ndarray], list[int]]:
    """Simulate the ring all-reduce (SUM) of ``N = len(arrays)`` ranks; ``arrays[r]`` is rank r's.

    The ranks form a ring: rank ``r`` only sends to rank ``(r + 1) % N``. Each rank cuts its
    (flattened) array into ``N`` chunks with ``np.array_split`` (chunk ``c`` is the same slice
    on every rank). Then, every step, ALL the ranks send one chunk AT THE SAME TIME (compute
    every message from the state at the start of the step, then deliver them):

    1. reduce-scatter, steps ``s = 0 … N-2``: rank ``r`` sends its chunk ``(r - s) % N`` to
       rank ``r + 1``, which ADDS it to its own copy of that chunk. Afterwards, rank ``r``
       holds the complete sum of chunk ``(r + 1) % N``.
    2. all-gather, steps ``s = 0 … N-2``: rank ``r`` sends its chunk ``(r + 1 - s) % N`` to
       rank ``r + 1``, which REPLACES its copy of that chunk with it.

    Returns ``(results, sent)``: ``results[r]`` is rank r's final array (same shape and dtype
    as the input; every one equals the sum of the inputs), ``sent[r]`` the number of values
    rank ``r`` sent in total. With ``M`` values per array divisible by ``N``, each rank sends
    ``2 * (N - 1) * M / N`` values, almost ``2 * M`` whatever ``N``.

    Raises:
        ValueError: if ``arrays`` is empty or the arrays do not all have the same shape.
    """
    n = len(arrays)
    if n == 0 or any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("need at least one array, all of the same shape")
    shape, dtype = arrays[0].shape, arrays[0].dtype
    chunks = [[c.copy() for c in np.array_split(np.asarray(a).ravel(), n)] for a in arrays]
    sent = [0] * n
    # reduce-scatter: after N-1 steps, rank r owns the full sum of chunk (r + 1) % N
    for s in range(n - 1):
        messages = [((r + 1) % n, (r - s) % n, chunks[r][(r - s) % n].copy()) for r in range(n)]
        for r, (target, c, data) in enumerate(messages):
            chunks[target][c] += data
            sent[r] += data.size
    # all-gather: each complete chunk travels once around the ring
    for s in range(n - 1):
        messages = [
            ((r + 1) % n, (r + 1 - s) % n, chunks[r][(r + 1 - s) % n].copy()) for r in range(n)
        ]
        for r, (target, c, data) in enumerate(messages):
            chunks[target][c] = data
            sent[r] += data.size
    results = [
        np.concatenate(rank_chunks).reshape(shape).astype(dtype, copy=False)
        for rank_chunks in chunks
    ]
    return results, sent
