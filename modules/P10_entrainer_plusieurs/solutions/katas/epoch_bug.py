"""P10 · The data that never changes order (P10.11, debugging).

A colleague trains with DDP on 4 ranks. ``epoch_orders`` returns, for one rank, the
indices of the examples it sees at each epoch, read from the DistributedSampler of its
training loop. Nothing crashes, but a reviewer noticed that the batches of every epoch
are exactly those of the first one, in the same order: the shuffling of the data is
much weaker than intended. Find and fix the bug in YOUR copy
(mon_travail/P10_entrainer_plusieurs/katas/epoch_bug.py), then run:

    python -m pytest modules/P10_entrainer_plusieurs/tests/test_epoch_bug.py -q

Print ``epoch_orders(12, 3, rank=0, epochs=3)``: what do you notice?
"""

from torch.utils.data import DataLoader, DistributedSampler


def epoch_orders(
    dataset_len: int, world_size: int, rank: int, epochs: int, seed: int = 0
) -> list[list[int]]:
    """Indices seen by ``rank`` at each epoch: ``result[e]`` lists those of epoch ``e``.

    The loop is the usual one: one ``DistributedSampler(shuffle=True, seed=seed)`` built
    once, one ``DataLoader`` over it (``batch_size=None``: one index at a time, here the
    index itself is the example), and one pass over the DataLoader per epoch. Each epoch
    must use a NEW random order, the same on every rank (each rank taking its own part).
    """
    dataset = list(range(dataset_len))
    sampler = DistributedSampler(
        dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=seed
    )
    loader = DataLoader(dataset, batch_size=None, sampler=sampler)
    orders = []
    for epoch in range(epochs):
        # The sampler draws its permutation with seed + epoch: without set_epoch, epoch
        # stays 0 and every epoch replays the same order. Call it BEFORE iterating.
        sampler.set_epoch(epoch)
        orders.append([int(i) for i in loader])
    return orders
