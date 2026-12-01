"""Tests of P10.8 (katas/sampler.py): the partition of a DistributedSampler.

Oracle: torch.utils.data.DistributedSampler itself (num_replicas and rank given, so no
process group is needed)."""

import pytest
from torch.utils.data import DistributedSampler


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def oracle(n, world_size, rank, shuffle=True, seed=0, epoch=0, drop_last=False):
    sampler = DistributedSampler(range(n), num_replicas=world_size, rank=rank, shuffle=shuffle,
                                 seed=seed, drop_last=drop_last)  # fmt: skip
    sampler.set_epoch(epoch)
    return list(sampler)


CASES = [
    (10, 3, False, False), (10, 3, True, False), (10, 3, True, True), (12, 4, True, False),
    (7, 2, False, True), (2, 4, True, False), (5, 5, True, True), (9, 1, True, False),
    (2, 5, True, False), (1, 3, False, False),  # padding longer than the list: several rounds
]  # fmt: skip


@pytest.mark.parametrize("n, world_size, shuffle, drop_last", CASES)
def test_shards_are_those_of_distributed_sampler(kata, n, world_size, shuffle, drop_last):
    m = kata("sampler")
    for epoch in (0, 3):
        for rank in range(world_size):
            got = m.shard_indices(n, world_size, rank, shuffle=shuffle, seed=7, epoch=epoch,
                                  drop_last=drop_last)  # fmt: skip
            want = oracle(n, world_size, rank, shuffle, 7, epoch, drop_last)
            if got != want:
                where = f"n={n}, world_size={world_size}, rank={rank}, shuffle={shuffle}"
                fail(
                    f"{where}, drop_last={drop_last}, epoch={epoch} : attendu {want}, obtenu {got}"
                )


def test_rank_must_be_valid(kata, expect_error):
    m = kata("sampler")
    expect_error(ValueError, lambda: m.shard_indices(10, 2, 2), "shard_indices(10, 2, rank=2)")
    expect_error(ValueError, lambda: m.shard_indices(10, 0, 0), "shard_indices(10, world_size=0)")


def test_check_partition_reports(kata):
    m = kata("sampler")
    report = m.check_partition([[0, 2, 4], [1, 3, 0]], 5)
    want = {"sizes": [3, 3], "covered": True, "missing": 0, "duplicates": 1, "disjoint": False,
            "out_of_range": 0}  # fmt: skip
    if report != want:
        fail(f"check_partition([[0, 2, 4], [1, 3, 0]], 5) : attendu {want}, obtenu {report}")
    report = m.check_partition([[0, 1], [1, 7], [9, 9]], 5)
    want = {"sizes": [2, 2, 2], "covered": False, "missing": 3, "duplicates": 2, "disjoint": False,
            "out_of_range": 3}  # fmt: skip
    if report != want:
        fail(f"check_partition([[0, 1], [1, 7], [9, 9]], 5) : attendu {want}, obtenu {report}")


def test_partition_of_trivision_train_set(kata):
    m = kata("sampler")
    shards = [m.shard_indices(1765, 4, r, seed=0, epoch=1) for r in range(4)]
    report = m.check_partition(shards, 1765)
    want = {"sizes": [442, 442, 442, 442], "covered": True, "missing": 0, "duplicates": 3,
            "disjoint": False, "out_of_range": 0}  # fmt: skip
    if report != want:
        fail(f"1 765 images d'entraînement sur 4 rangs : attendu {want} (3 index de remplissage), "
             f"obtenu {report}")  # fmt: skip
