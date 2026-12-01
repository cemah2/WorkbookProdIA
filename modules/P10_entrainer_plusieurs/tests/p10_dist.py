"""Helpers of the P10 tests: run a function in several processes joined by a gloo group.

Each test that needs ``torch.distributed`` starts real processes (``spawn``: fresh Python
interpreters), joins them in a process group with the gloo backend (a file on the disk
serves as the meeting point), runs the same function on every rank, and collects what
each rank returns. A rank that still raises ``NotImplementedError`` shows the kata as ⏳.
"""

from __future__ import annotations

import datetime
import importlib.util
import multiprocessing as mp
import os
import queue
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel


def load_kata(path: str) -> Any:
    """Import a kata file from its path (inside a child process).

    As ``conftest.load_file`` does, the kata's folder is importable while the file loads:
    a kata may import another one of the same folder (``from safe_save import …``).
    """
    folder = str(Path(path).resolve().parent)
    spec = importlib.util.spec_from_file_location(f"p10_kata_{Path(path).stem}_{os.getpid()}", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, folder)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(folder)
    return module


def _child(fn: Callable, rank: int, world_size: int, store: str, results: Any, args: tuple) -> None:
    torch.set_num_threads(1)  # several processes share the cores
    try:
        dist.init_process_group(
            "gloo",
            init_method=f"file://{store}",
            rank=rank,
            world_size=world_size,
            timeout=datetime.timedelta(seconds=20),
        )
        try:
            outcome = ("ok", fn(rank, world_size, *args))
        finally:
            dist.destroy_process_group()
    except NotImplementedError as error:
        outcome = ("todo", str(error))
    except BaseException as error:  # noqa: BLE001 (reported to the parent process)
        one_line = " ".join(str(error).split())  # the test summary shows one line
        outcome = ("error", f"{type(error).__name__}: {one_line}")
    results.put((rank, outcome))


def run_ranks(fn: Callable, world_size: int, *args: Any, timeout: float = 90) -> list[Any]:
    """Run ``fn(rank, world_size, *args)`` in ``world_size`` processes; return their results.

    ``fn`` must be a module-level function of a test file (it is sent to the children by
    name). Fails the test with a French message if a rank raises or if the processes hang.
    """
    context = mp.get_context("spawn")
    results = context.Queue()
    with tempfile.TemporaryDirectory() as folder:
        store = os.path.join(folder, "store")
        processes = [
            context.Process(target=_child, args=(fn, rank, world_size, store, results, args))
            for rank in range(world_size)
        ]
        for process in processes:
            process.start()
        outcomes: dict[int, tuple[str, Any]] = {}
        deadline = time.monotonic() + timeout
        while len(outcomes) < world_size and time.monotonic() < deadline:
            try:
                rank, outcome = results.get(timeout=1)
            except queue.Empty:
                continue
            outcomes[rank] = outcome
        for process in processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
    for rank in range(world_size):
        status, payload = outcomes.get(rank, (None, None))
        if status == "todo":
            raise NotImplementedError(payload)
    missing = [rank for rank in range(world_size) if rank not in outcomes]
    if missing:
        pytest.fail(
            f"processus distribués : attendu {world_size} rangs qui terminent, obtenu les rangs "
            f"{missing} bloqués après {timeout:.0f} s (un rang attend-il un appel collectif que "
            "les autres ne font pas ?)",
            pytrace=False,
        )
    for rank in range(world_size):
        status, payload = outcomes[rank]
        if status == "error":
            pytest.fail(f"rang {rank} : attendu aucune erreur, obtenu {payload}", pytrace=False)
    return [outcomes[rank][1] for rank in range(world_size)]


# ---------------------------------------------------------------------------
# What each rank runs, test by test (module-level functions: spawn sends them by name)
# ---------------------------------------------------------------------------


def mean_worker(rank: int, world_size: int, path: str) -> list[float]:
    m = load_kata(path)
    tensor = torch.tensor([float(rank + 1), 2.0 * (rank + 1), -1.0])
    out = m.all_reduce_mean(tensor)
    return [tensor.tolist(), None if out is None else out.tolist()]


def gradients_worker(rank: int, world_size: int, path: str) -> list[list[float]]:
    m = load_kata(path)
    torch.manual_seed(0)  # the same model on every rank
    model = nn.Sequential(nn.Linear(3, 2), nn.Linear(2, 1))
    model[1].bias.requires_grad_(False)  # a parameter without gradient
    torch.manual_seed(100 + rank)  # different data on every rank
    model(torch.randn(4, 3)).sum().backward()
    m.average_gradients(model)
    return [p.grad.flatten().tolist() for p in model.parameters() if p.grad is not None]


def make_mlp(seed: int = 0) -> nn.Module:
    """The small model of the equivalence tests (no BatchNorm: see P10 §3)."""
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(5, 8), nn.Tanh(), nn.Linear(8, 3))


def make_batches(steps: int, size: int, seed: int = 1) -> list[tuple[torch.Tensor, torch.Tensor]]:
    generator = torch.Generator().manual_seed(seed)
    return [
        (
            torch.randn(size, 5, generator=generator),
            torch.randint(0, 3, (size,), generator=generator),
        )
        for _ in range(steps)
    ]


def ddp_worker(rank: int, world_size: int, steps: int, size: int) -> list[list[float]]:
    """A real DDP run: rank r trains on its shard (torch.tensor_split) of each global batch."""
    model = DistributedDataParallel(make_mlp())
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    for inputs, targets in make_batches(steps, size):
        x = torch.tensor_split(inputs, world_size)[rank]
        y = torch.tensor_split(targets, world_size)[rank]
        optimizer.zero_grad()
        nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()
    return [p.detach().flatten().tolist() for p in model.module.parameters()]


def save_worker(rank: int, world_size: int, path: str, folder: str) -> dict:
    """Every rank saves through the kata, then loads; returns what it saw."""
    m = load_kata(path)
    torch.manual_seed(0)
    model = DistributedDataParallel(nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2)))
    state = {"model": m.unwrap(model).state_dict(), "epoch": 5}
    target = os.path.join(folder, "ckpt.pt")
    wrote = m.save_checkpoint(state, target, rank=rank, barrier=dist.barrier)
    loaded = m.load_checkpoint(target)  # right after the barrier: the file must be complete
    return {"wrote": wrote, "keys": sorted(loaded["model"]), "epoch": loaded["epoch"],
            "files": sorted(os.listdir(folder))}  # fmt: skip


def checkpoint_bug_worker(rank: int, world_size: int, path: str, folder: str) -> dict:
    """Every rank calls end_of_epoch with a DDP model, then loads the file into a plain model."""
    m = load_kata(path)
    torch.manual_seed(0)
    model = DistributedDataParallel(nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2)))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    target = os.path.join(folder, "last.pt")
    m.end_of_epoch(model, optimizer, 7, target, rank=rank, barrier=dist.barrier)
    plain = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2))
    state = torch.load(target, weights_only=True)
    plain.load_state_dict(state["model"])  # strict: raises if the keys are wrong
    return {"epoch": state["epoch"], "files": sorted(os.listdir(folder))}
