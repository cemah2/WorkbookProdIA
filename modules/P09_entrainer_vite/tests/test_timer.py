"""Tests of P09.7 (modules/P09_entrainer_vite/katas/timer.py).

Oracle: a fake clock and a fake synchronization that record the order of every call."""

import statistics
import time

import pytest
import torch


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


class Recorder:
    """A fake world: fn, sync and clock append to the same log; the clock advances by steps."""

    def __init__(self, durations):
        self.log = []
        self.now = 0.0
        self.durations = list(durations)  # how long each call of fn "lasts"

    def fn(self):
        self.log.append("fn")
        self.now += self.durations.pop(0)

    def sync(self):
        self.log.append("sync")

    def clock(self):
        self.log.append("clock")
        return self.now


def test_warmup_is_not_timed_and_stats_are_right(kata):
    m = kata("timer")
    world = Recorder([100.0, 100.0, 0.3, 0.1, 0.2, 0.5])  # 2 slow warm-up calls, then 4 runs
    result = m.benchmark(world.fn, warmup=2, repeats=4, sync=world.sync, clock=world.clock)
    times = result["times"] if isinstance(result, dict) else None
    if times is None or [round(t, 9) for t in times] != [0.3, 0.1, 0.2, 0.5]:
        fail(
            f"times : attendu [0.3, 0.1, 0.2, 0.5] (les 2 appels d'échauffement ne comptent pas), "
            f"obtenu {times}"
        )
    expected = {
        "median": 0.25,
        "min": 0.1,
        "mean": 0.275,
        "std": statistics.pstdev([0.3, 0.1, 0.2, 0.5]),
    }
    for key, value in expected.items():
        if abs(result.get(key, float("nan")) - value) > 1e-9:
            fail(f"{key} : attendu {value:.4f}, obtenu {result.get(key)}")


def test_each_run_is_sync_clock_fn_sync_clock(kata):
    m = kata("timer")
    world = Recorder([1.0, 2.0, 3.0])
    m.benchmark(world.fn, warmup=1, repeats=2, sync=world.sync, clock=world.clock)
    expected = ["fn"] + ["sync", "clock", "fn", "sync", "clock"] * 2
    if world.log != expected:
        fail(f"ordre des appels : attendu {expected}, obtenu {world.log}")


def test_single_run_and_invalid_arguments(kata, expect_error):
    m = kata("timer")
    world = Recorder([0.0, 0.7])
    result = m.benchmark(world.fn, warmup=1, repeats=1, sync=world.sync, clock=world.clock)
    if result["std"] != 0 or abs(result["median"] - 0.7) > 1e-12:
        fail(f"un seul passage de 0.7 s : attendu median 0.7 et std 0, obtenu {result}")
    expect_error(ValueError, lambda: m.benchmark(lambda: None, repeats=0), "repeats=0")
    expect_error(ValueError, lambda: m.benchmark(lambda: None, warmup=-1), "warmup=-1")


def test_real_clock_measures_a_sleep(kata):
    m = kata("timer")
    result = m.benchmark(lambda: time.sleep(0.01), warmup=0, repeats=3)
    if not 0.009 <= result["median"] <= 0.1:
        fail(f"médiane de time.sleep(0.01) : attendu environ 0.01 s, obtenu {result['median']}")


def test_sync_for_picks_the_right_function(kata):
    m = kata("timer")
    for device in ("cpu", torch.device("cpu"), "meta"):
        sync = m.sync_for(device)
        if sync is torch.cuda.synchronize or sync() is not None:
            fail(f"sync_for({device!r}) : attendu une fonction qui ne fait rien, obtenu {sync}")
    for device in ("cuda", "cuda:1", torch.device("cuda", 0)):
        if m.sync_for(device) is not torch.cuda.synchronize:
            fail(
                f"sync_for({device!r}) : attendu torch.cuda.synchronize (sans l'appeler), "
                f"obtenu {m.sync_for(device)}"
            )
