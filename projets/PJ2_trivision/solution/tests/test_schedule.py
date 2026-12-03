"""Contract of lr_factor (milestone J2)."""

import math

import pytest
import torch

from trivision.schedule import lr_factor, make_scheduler


def test_documented_example():
    got = [round(lr_factor(s, 10, 2), 3) for s in range(10)]
    assert got == [0.5, 1.0, 1.0, 0.95, 0.812, 0.611, 0.389, 0.188, 0.05, 0.0]


def test_linear_warmup_then_cosine_to_the_final_factor():
    total, warmup, final = 100, 10, 0.1
    values = [lr_factor(s, total, warmup, final) for s in range(total)]
    assert values[:warmup] == pytest.approx([(s + 1) / warmup for s in range(warmup)])
    assert values[warmup] == pytest.approx(1.0)
    assert values[-1] == pytest.approx(final)
    middle = warmup + (total - 1 - warmup) / 2
    assert lr_factor(int(middle), total, warmup, final) == pytest.approx(
        final + (1 - final) * 0.5 * (1 + math.cos(math.pi * (int(middle) - warmup) / 89))
    )
    decay = values[warmup:]
    assert all(a >= b for a, b in zip(decay, decay[1:], strict=False)), "no rise after warmup"
    assert lr_factor(150, total, warmup, final) == pytest.approx(final)


def test_no_warmup():
    assert lr_factor(0, 5, 0) == pytest.approx(1.0)
    assert lr_factor(4, 5, 0) == pytest.approx(0.0)


def test_no_step_left_for_the_decay():
    assert lr_factor(0, 1, 0) == pytest.approx(1.0)
    assert [lr_factor(s, 3, 2) for s in range(3)] == pytest.approx([0.5, 1.0, 1.0])


@pytest.mark.parametrize("args", [(0, 0, 0), (0, 10, 10), (0, 10, -1), (-1, 10, 2)])
def test_bad_arguments(args):
    with pytest.raises(ValueError):
        lr_factor(*args)


def test_scheduler_drives_every_parameter_group():
    w = torch.nn.Parameter(torch.zeros(1))
    b = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([{"params": [w], "lr": 0.1}, {"params": [b], "lr": 0.01}])
    scheduler = make_scheduler(optimizer, total_steps=10, warmup_steps=2)
    assert [g["lr"] for g in optimizer.param_groups] == pytest.approx([0.05, 0.005])
    optimizer.step()
    scheduler.step()
    assert [g["lr"] for g in optimizer.param_groups] == pytest.approx([0.1, 0.01])
