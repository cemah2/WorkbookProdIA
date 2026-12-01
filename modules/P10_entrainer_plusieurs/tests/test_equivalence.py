"""Tests of P10.9 (katas/equivalence.py): DDP on N ranks compared with one big batch.

Oracles: a single model trained on the whole batch; a REAL DistributedDataParallel run in
2 or 4 processes (gloo); the formulas of the scaling rules."""

import math
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))  # p10_dist, next to this file
from p10_dist import ddp_worker, make_batches, make_mlp, run_ranks  # noqa: E402


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def simulate(m, n_replicas, steps, size):
    replicas = [make_mlp() for _ in range(n_replicas)]
    optimizers = [torch.optim.SGD(r.parameters(), lr=0.1, momentum=0.9) for r in replicas]
    losses = [m.simulated_ddp_step(replicas, optimizers, nn.functional.cross_entropy, x, y)
              for x, y in make_batches(steps, size)]  # fmt: skip
    return replicas, losses


def flat(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def test_replicas_stay_identical(kata):
    replicas, _ = simulate(kata("equivalence"), 3, steps=3, size=12)
    for r in (1, 2):
        if not torch.equal(flat(replicas[0]), flat(replicas[r])):
            fail(f"après 3 pas : attendu des copies identiques, obtenu la copie {r} différente de "
                 f"la copie 0 (max écart "
                 f"{(flat(replicas[0]) - flat(replicas[r])).abs().max():.2e})")  # fmt: skip


def test_equal_shards_equal_one_big_batch(kata):
    replicas, losses = simulate(kata("equivalence"), 4, steps=3, size=16)
    model = make_mlp()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    big_losses = []
    for x, y in make_batches(3, 16):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
        big_losses.append(loss.item())
    gap = (flat(replicas[0]) - flat(model)).abs().max().item()
    if gap > 1e-6:
        fail(f"4 copies, batches de 16 (4 exemples par copie), 3 pas : attendu les poids du grand "
             f"batch, obtenu un écart maximal de {gap:.2e}")  # fmt: skip
    if not all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(losses, big_losses, strict=True)):
        fail(f"losses rendues : attendu celles du grand batch {big_losses}, obtenu {losses}")


@pytest.mark.parametrize("world_size, size", [(2, 12), (4, 10)])
def test_simulation_matches_a_real_ddp(kata, world_size, size):
    m = kata("equivalence")
    replicas, _ = simulate(m, world_size, steps=3, size=size)
    real = run_ranks(ddp_worker, world_size, 3, size)
    got = flat(replicas[0])
    for rank, params in enumerate(real):
        want = torch.tensor([v for p in params for v in p])
        gap = (got - want).abs().max().item()
        if gap > 1e-5:
            shards = [len(s) for s in torch.tensor_split(torch.zeros(size), world_size)]
            fail(f"{world_size} rangs, batches de {size} (morceaux {shards}) : attendu les poids "
                 f"d'un vrai DDP (rang {rank}), obtenu un écart maximal de {gap:.2e}")  # fmt: skip


def test_errors(kata, expect_error):
    m = kata("equivalence")
    replicas = [make_mlp(), make_mlp()]
    optimizers = [torch.optim.SGD(r.parameters(), lr=0.1) for r in replicas]
    x, y = make_batches(1, 1)[0]
    expect_error(ValueError, lambda: m.simulated_ddp_step(replicas, optimizers,
                 nn.functional.cross_entropy, x, y), "1 exemple pour 2 copies")  # fmt: skip
    expect_error(ValueError, lambda: m.simulated_ddp_step(replicas, optimizers[:1],
                 nn.functional.cross_entropy, *make_batches(1, 4)[0]), "2 copies, 1 "
                                                                       "optimiseur")  # fmt: skip


def test_scaled_learning_rate(kata, expect_error):
    m = kata("equivalence")
    cases = [((0.1, 256, 1024, "linear"), 0.4), ((1e-3, 64, 256, "sqrt"), 2e-3),
             ((3e-4, 64, 512, "none"), 3e-4), ((0.2, 128, 64, "linear"), 0.1)]  # fmt: skip
    for args, want in cases:
        got = m.scaled_learning_rate(*args)
        if not math.isclose(got, want, rel_tol=1e-9):
            fail(f"scaled_learning_rate{args} : attendu {want}, obtenu {got}")
    expect_error(ValueError, lambda: m.scaled_learning_rate(0.1, 64, 128, "cubic"), "règle 'cubic'")
    expect_error(ValueError, lambda: m.scaled_learning_rate(0.1, 0, 128), "base_batch=0")
