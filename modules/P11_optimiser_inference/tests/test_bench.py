"""Tests of P11.8 (katas/bench.py): latency percentiles and throughput per batch size.

Oracles: a fake clock that only moves inside run(b), by known durations (the warm-up calls
are made very slow, to see if they are timed), and np.percentile on the same durations."""

import numpy as np
import pytest


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


class FakeService:
    """run(b) advances a fake clock: 1 s for each warm-up call, then known durations."""

    def __init__(self, warmup: int, durations: dict[int, list[float]]) -> None:
        self.now = 0.0
        self.warmup = warmup
        self.durations = durations
        self.calls: list[int] = []

    def clock(self) -> float:
        return self.now

    def run(self, b: int) -> None:
        index = sum(1 for c in self.calls if c == b)
        self.calls.append(b)
        if index < self.warmup:
            self.now += 1.0
        else:
            self.now += self.durations[b][index - self.warmup]


def durations_for(b: int, n: int) -> list[float]:
    rng = np.random.default_rng(b)
    return list(0.002 * b + rng.exponential(0.001, n))


def test_calls_and_order(kata):
    service = FakeService(2, {1: durations_for(1, 7), 8: durations_for(8, 7)})
    kata("bench").latency_profile(service.run, [8, 1], warmup=2, iters=7, clock=service.clock)
    want = [8] * 9 + [1] * 9
    if service.calls != want:
        fail(f"appels de run : attendu {want} (pour chaque taille, l'échauffement puis les "
             f"mesures), obtenu {service.calls}")  # fmt: skip


def test_percentiles_and_throughput(kata):
    iters = 40
    durations = {1: durations_for(1, iters), 4: durations_for(4, iters)}
    service = FakeService(3, durations)
    profile = kata("bench").latency_profile(
        service.run, [1, 4], warmup=3, iters=iters, clock=service.clock
    )
    if sorted(profile) != [1, 4]:
        fail(f"clés du profil : attendu [1, 4], obtenu {sorted(profile)}")
    for b in (1, 4):
        ms = np.array(durations[b]) * 1000
        want = {
            "p50_ms": np.percentile(ms, 50),
            "p95_ms": np.percentile(ms, 95),
            "p99_ms": np.percentile(ms, 99),
            "mean_ms": ms.mean(),
            "images_per_s": b * iters / sum(durations[b]),
        }
        got = profile[b]
        if set(got) != set(want):
            fail(f"batch {b} : attendu les clés {sorted(want)}, obtenu {sorted(got)}")
        for key, value in want.items():
            if got[key] == pytest.approx(value, rel=1e-9):
                continue
            hint = " (l'échauffement est-il chronométré ?)" if got[key] > 100 else ""
            fail(f"batch {b}, {key} : attendu {value:.4f}, obtenu {got[key]:.4f}{hint}")


def test_bad_arguments(kata, expect_error):
    m = kata("bench")
    expect_error(ValueError, lambda: m.latency_profile(lambda b: None, []), "batch_sizes vide")
    expect_error(ValueError, lambda: m.latency_profile(lambda b: None, [0]), "une taille 0")
    expect_error(ValueError, lambda: m.latency_profile(lambda b: None, [1], iters=0), "iters=0")
    expect_error(ValueError, lambda: m.latency_profile(lambda b: None, [1], warmup=-1),
                 "warmup=-1")  # fmt: skip


def make_profile(rows):
    return {b: {"p50_ms": p99 / 2, "p95_ms": p99 * 0.9, "p99_ms": p99, "mean_ms": p99 / 2,
                "images_per_s": ips} for b, p99, ips in rows}  # fmt: skip


@pytest.mark.parametrize(
    ("budget", "want"), [(10.0, 4), (30.0, 16), (5.0, None), (9.0, 4), (1000.0, 16)]
)
def test_best_batch_size(kata, budget, want):
    profile = make_profile([(1, 6.0, 200.0), (4, 9.0, 500.0), (16, 30.0, 900.0)])
    got = kata("bench").best_batch_size(profile, budget)
    if got != want:
        fail(f"best_batch_size avec p99 = 6, 9, 30 ms et 200, 500, 900 img/s, budget {budget} ms :"
             f" attendu {want}, obtenu {got}")  # fmt: skip


def test_best_batch_size_tie_goes_to_the_smaller_batch(kata):
    profile = make_profile([(8, 12.0, 700.0), (2, 4.0, 700.0), (4, 8.0, 650.0)])
    got = kata("bench").best_batch_size(profile, 20.0)
    if got != 2:
        fail(f"débits égaux pour les batches 2 et 8 : attendu le plus petit, 2, obtenu {got}")


def test_budget_report(kata):
    profile = make_profile([(4, 9.0, 500.4), (1, 6.0, 200.0), (16, 30.0, 899.6)])
    profile[4]["p50_ms"] = 3.1
    got = kata("bench").budget_report(profile, 10.0)
    want = [
        "b=1: p50 3.00 ms, p99 6.00 ms, 200 img/s, ok",
        "b=4: p50 3.10 ms, p99 9.00 ms, 500 img/s, ok",
        "b=16: p50 15.00 ms, p99 30.00 ms, 900 img/s, over budget",
    ]
    if got != want:
        fail(f"budget_report : attendu {want}, obtenu {got}")
