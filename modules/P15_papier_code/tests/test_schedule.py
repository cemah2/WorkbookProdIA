"""Tests of P15.9 (katas/schedule.py): linear warmup then cosine, as in Bag of Tricks.

Oracle: PyTorch 2.11's ``SequentialLR`` chaining ``LinearLR(start_factor=1/m, end_factor=1,
total_iters=m-1)`` (batch i of the warmup gets iη/m) and ``CosineAnnealingLR(T_max=T)``."""

import math
import warnings

import pytest
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def oracle_lrs(base_lr, warmup, total, eta_min=0.0):
    """Learning rates of batches 0 … total - 1 given by PyTorch's own schedulers."""
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=base_lr)
    cosine = CosineAnnealingLR(opt, T_max=total - warmup, eta_min=eta_min)
    if warmup == 0:
        sched = cosine
    else:
        linear = LinearLR(opt, start_factor=1 / warmup, end_factor=1.0, total_iters=warmup - 1)
        sched = SequentialLR(opt, [linear, cosine], milestones=[warmup])
    lrs = []
    for _ in range(total):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    return lrs


@pytest.mark.parametrize("warmup,total,eta_min", [(5, 40, 0.0), (1, 12, 0.0), (8, 30, 1e-3)])
def test_function_matches_pytorch(kata, warmup, total, eta_min):
    f = kata("schedule").warmup_cosine_lr
    want = oracle_lrs(0.4, warmup, total, eta_min)
    got = [f(s, 0.4, warmup, total, eta_min) for s in range(total)]
    for s, (g, w) in enumerate(zip(got, want, strict=True)):
        if not math.isclose(g, w, rel_tol=1e-6, abs_tol=1e-12):
            fail(
                f"warmup_cosine_lr(step={s}, 0.4, warmup={warmup}, total={total}, "
                f"eta_min={eta_min}) : attendu {w:.6f}, obtenu {g!r}"
            )


def test_function_known_values(kata):
    f = kata("schedule").warmup_cosine_lr
    got = [round(f(s, 1.0, 2, 6), 3) for s in range(8)]
    want = [0.5, 1.0, 1.0, 0.854, 0.5, 0.146, 0.0, 0.0]
    if got != want:
        fail(f"warmup_cosine_lr(s, 1.0, 2, 6) pour s = 0…7 : attendu {want}, obtenu {got}")


def test_function_without_warmup_is_cosine_annealing(kata):
    f = kata("schedule").warmup_cosine_lr
    want = oracle_lrs(0.1, 0, 20)
    got = [f(s, 0.1, 0, 20) for s in range(20)]
    if not all(
        math.isclose(g, w, rel_tol=1e-6, abs_tol=1e-12) for g, w in zip(got, want, strict=True)
    ):
        fail(
            f"warmup_steps = 0 : attendu CosineAnnealingLR {[round(w, 4) for w in want[:5]]}…, "
            f"obtenu {[round(g, 4) for g in got[:5]]}…"
        )


def test_function_stays_at_eta_min_after_the_end(kata):
    f = kata("schedule").warmup_cosine_lr
    got = [f(s, 0.1, 2, 10, 0.001) for s in (10, 11, 15, 1000)]
    if not all(math.isclose(g, 0.001) for g in got):
        fail(
            f"steps ≥ total_steps : attendu eta_min = 0.001 (pas une remontée comme "
            f"CosineAnnealingLR), obtenu {got}"
        )


@pytest.mark.parametrize(
    "bad",
    [
        ("step = -1", (-1, 0.1, 2, 10)),
        ("total_steps = warmup_steps", (0, 0.1, 10, 10)),
        ("warmup_steps = -2", (0, 0.1, -2, 10)),
        ("base_lr = -0.1", (0, -0.1, 2, 10)),
    ],
    ids=lambda bad: bad[0],
)
def test_function_rejects_bad_arguments(kata, expect_error, bad):
    name, args = bad
    f = kata("schedule").warmup_cosine_lr
    expect_error(ValueError, lambda: f(*args), f"warmup_cosine_lr avec {name}")


def make_optimizer(lrs=(0.1,)):
    groups = [{"params": [torch.nn.Parameter(torch.zeros(1))], "lr": lr} for lr in lrs]
    return torch.optim.SGD(groups, lr=lrs[0], momentum=0.9)


def run(sched_cls, opt, steps, **kwargs):
    sched = sched_cls(opt, **kwargs)
    seen = []
    for _ in range(steps):
        seen.append([g["lr"] for g in opt.param_groups])
        opt.step()
        sched.step()
    return sched, seen


def test_scheduler_matches_pytorch(kata):
    cls = kata("schedule").WarmupCosineLR
    opt = make_optimizer()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a warning from PyTorch means a wrong use of the API
        try:
            _, seen = run(cls, opt, 50, warmup_steps=10, total_steps=50, eta_min=1e-4)
        except Warning as w:
            fail(f"WarmupCosineLR : attendu aucun avertissement de PyTorch, obtenu « {w} »")
    want = oracle_lrs(0.1, 10, 50, 1e-4)
    for s, (g, w) in enumerate(zip(seen, want, strict=True)):
        if not math.isclose(g[0], w, rel_tol=1e-6):
            fail(
                f"WarmupCosineLR, lr du batch {s} (après {s} appel(s) à step()) : attendu "
                f"{w:.6f}, obtenu {g[0]!r}"
            )


def test_scheduler_several_groups(kata):
    cls = kata("schedule").WarmupCosineLR
    opt = make_optimizer((0.1, 0.01))
    sched, seen = run(cls, opt, 12, warmup_steps=4, total_steps=12)
    f = kata("schedule").warmup_cosine_lr
    for s, g in enumerate(seen):
        want = [f(s, 0.1, 4, 12), f(s, 0.01, 4, 12)]
        if not all(
            math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-15) for a, b in zip(g, want, strict=True)
        ):
            fail(
                f"deux groupes (lr 0.1 et 0.01), batch {s} : attendu {want}, obtenu {g} "
                "(chaque groupe a son propre pic, self.base_lrs)"
            )
    if sched.get_last_lr() != [gr["lr"] for gr in opt.param_groups]:
        fail(
            f"get_last_lr() : attendu {[gr['lr'] for gr in opt.param_groups]}, "
            f"obtenu {sched.get_last_lr()}"
        )


def test_scheduler_resumes_from_state_dict(kata):
    cls = kata("schedule").WarmupCosineLR
    opt = make_optimizer()
    sched, _ = run(cls, opt, 7, warmup_steps=3, total_steps=20)
    state = sched.state_dict()
    opt_state = opt.state_dict()

    opt2 = make_optimizer()
    opt2.load_state_dict(opt_state)
    sched2 = cls(opt2, warmup_steps=3, total_steps=20)
    sched2.load_state_dict(state)
    got, want = [], []
    for _ in range(5):
        opt.step()
        sched.step()
        opt2.step()
        sched2.step()
        want.append(opt.param_groups[0]["lr"])
        got.append(opt2.param_groups[0]["lr"])
    if not all(math.isclose(a, b, rel_tol=1e-9) for a, b in zip(got, want, strict=True)):
        fail(
            f"reprise après load_state_dict : attendu la suite {[round(w, 5) for w in want]}, "
            f"obtenu {[round(g, 5) for g in got]}"
        )


def test_scheduler_rejects_bad_arguments(kata, expect_error):
    cls = kata("schedule").WarmupCosineLR
    expect_error(
        ValueError,
        lambda: cls(make_optimizer(), warmup_steps=10, total_steps=10),
        "WarmupCosineLR(warmup_steps=10, total_steps=10)",
    )
