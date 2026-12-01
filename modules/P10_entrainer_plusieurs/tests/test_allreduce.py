"""Tests of P10.7 (katas/allreduce.py): all-reduce with torch.distributed, then simulated.

Oracles: the mean computed in one process; np.sum for the ring; the number of values a
ring all-reduce must send (2 (N - 1) M / N per rank)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))  # p10_dist, next to this file
from p10_dist import gradients_worker, mean_worker, run_ranks  # noqa: E402


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def _local_gradients(rank: int) -> list[torch.Tensor]:
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(3, 2), nn.Linear(2, 1))
    model[1].bias.requires_grad_(False)
    torch.manual_seed(100 + rank)
    model(torch.randn(4, 3)).sum().backward()
    return [p.grad.flatten() for p in model.parameters() if p.grad is not None]


def test_all_reduce_mean_with_three_ranks(kata):
    path = kata("allreduce").__file__
    results = run_ranks(mean_worker, 3, path)
    want = [2.0, 4.0, -1.0]  # mean of [1, 2, -1], [2, 4, -1], [3, 6, -1]
    for rank, (tensor, returned) in enumerate(results):
        if not np.allclose(tensor, want):
            fail(f"rang {rank}, tenseur après all_reduce_mean : attendu {want} (la moyenne des 3 "
                 f"rangs, en place), obtenu {tensor}")  # fmt: skip
        if returned is None or not np.allclose(returned, want):
            fail(f"rang {rank}, valeur rendue : attendu le tenseur {want}, obtenu {returned}")


def test_average_gradients_matches_the_mean_of_the_ranks(kata):
    path = kata("allreduce").__file__
    results = run_ranks(gradients_worker, 2, path)
    want = [(a + b) / 2 for a, b in zip(_local_gradients(0), _local_gradients(1), strict=True)]
    for rank, grads in enumerate(results):
        if len(grads) != len(want):
            fail(f"rang {rank} : attendu {len(want)} gradients, obtenu {len(grads)}")
        for k, (got, expected) in enumerate(zip(grads, want, strict=True)):
            if not torch.allclose(torch.tensor(got), expected, atol=1e-6):
                fail(f"rang {rank}, gradient du paramètre {k} : attendu la moyenne des deux rangs "
                     f"{expected.tolist()}, obtenu {got}")  # fmt: skip


@pytest.mark.parametrize("n, m", [(2, 6), (3, 7), (4, 12), (5, 3), (1, 4)])
def test_ring_all_reduce_sums_on_every_rank(kata, n, m):
    rng = np.random.default_rng(n * 10 + m)
    arrays = [rng.integers(-5, 6, size=(m,)).astype(np.float64) for _ in range(n)]
    results, sent = kata("allreduce").ring_all_reduce(arrays)
    want = np.sum(arrays, axis=0)
    if len(results) != n:
        fail(f"{n} rangs : attendu {n} tableaux, obtenu {len(results)}")
    for r, got in enumerate(results):
        if got.shape != want.shape or not np.allclose(got, want):
            fail(f"{n} rangs, {m} valeurs : attendu sur le rang {r} la somme {want.tolist()}, "
                 f"obtenu {np.asarray(got).tolist()}")  # fmt: skip
    if sum(sent) != 2 * (n - 1) * m:
        fail(f"{n} rangs, {m} valeurs : attendu {2 * (n - 1) * m} valeurs envoyées en tout "
             f"(chaque morceau voyage N - 1 fois par phase), obtenu {sum(sent)}")  # fmt: skip


def test_ring_traffic_per_rank_and_shapes(kata, expect_error):
    m = kata("allreduce")
    arrays = [np.full((2, 6), float(r)) for r in range(4)]
    results, sent = m.ring_all_reduce(arrays)
    if results[0].shape != (2, 6):
        fail(f"forme du résultat : attendu (2, 6), obtenu {results[0].shape}")
    if sent != [18, 18, 18, 18]:
        fail(f"valeurs envoyées par rang (4 rangs, 12 valeurs) : attendu [18, 18, 18, 18] "
             f"(2 × 3 × 12 / 4), obtenu {sent}")  # fmt: skip
    if [a.tolist() for a in arrays] != [np.full((2, 6), float(r)).tolist() for r in range(4)]:
        fail("tableaux d'entrée : attendu inchangés, obtenu modifiés")
    expect_error(ValueError, lambda: m.ring_all_reduce([]), "ring_all_reduce([])")
    expect_error(ValueError, lambda: m.ring_all_reduce([np.zeros(3), np.zeros(4)]),
                 "ring_all_reduce avec des formes différentes")  # fmt: skip
