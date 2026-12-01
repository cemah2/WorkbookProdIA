"""Tests of P10.11 (katas/epoch_bug.py): a new order at each epoch, a partition per epoch.

Oracle: DistributedSampler used as its documentation asks (set_epoch every epoch)."""

import pytest
from torch.utils.data import DistributedSampler


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def oracle(n, world_size, rank, epochs, seed):
    sampler = DistributedSampler(
        range(n), num_replicas=world_size, rank=rank, shuffle=True, seed=seed
    )
    out = []
    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        out.append(list(sampler))
    return out


def test_each_epoch_has_a_new_order(kata):
    orders = kata("epoch_bug").epoch_orders(40, 4, rank=1, epochs=3, seed=5)
    if len(orders) != 3:
        fail(f"epochs=3 : attendu 3 listes, obtenu {len(orders)}")
    if orders[0] == orders[1] or orders[1] == orders[2]:
        fail(f"rang 1, ordres des epochs 0, 1, 2 : attendu trois ordres différents, obtenu "
             f"{orders[0][:5]}…, {orders[1][:5]}…, {orders[2][:5]}… (des epochs "
             f"identiques)")  # fmt: skip


def test_orders_are_those_of_the_documented_loop(kata):
    m = kata("epoch_bug")
    for rank in range(3):
        got = m.epoch_orders(12, 3, rank=rank, epochs=3, seed=0)
        want = oracle(12, 3, rank, 3, 0)
        if got != want:
            fail(f"rang {rank}, 12 exemples, 3 rangs, 3 epochs : attendu {want}, obtenu {got}")


def test_every_epoch_is_split_between_ranks_in_a_new_order(kata):
    m = kata("epoch_bug")
    per_rank = [m.epoch_orders(12, 3, rank=r, epochs=2, seed=1) for r in range(3)]
    for epoch in range(2):
        seen = sorted(i for r in range(3) for i in per_rank[r][epoch])
        if seen != list(range(12)):
            fail(f"epoch {epoch}, réunion des 3 rangs : attendu chaque index 0 … 11 une fois, "
                 f"obtenu {seen}")  # fmt: skip
    if all(per_rank[r][0] == per_rank[r][1] for r in range(3)):
        fail("3 rangs, epochs 0 et 1 : attendu un nouvel ordre à l'epoch 1, obtenu sur chaque rang "
             "les mêmes index dans le même ordre qu'à l'epoch 0")  # fmt: skip
