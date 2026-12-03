"""Two real processes (gloo, CPU), as launched by torchrun: the training stays consistent."""

import faulthandler
import os
import socket
import time

import pytest
import torch.multiprocessing as mp

from trivision import train
from trivision.checkpoint import load_checkpoint

from .conftest import fast_overrides


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def worker(rank: int, world: int, port: int, argv: list[str]) -> None:
    # a process stuck for 120 s prints where it is and exits: the test fails instead of hanging
    faulthandler.dump_traceback_later(120, exit=True)
    os.environ.update({"RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": str(world),
                       "LOCAL_WORLD_SIZE": str(world), "MASTER_ADDR": "127.0.0.1",
                       "MASTER_PORT": str(port)})  # fmt: skip
    train.main(argv)


def test_two_processes(tiny_root, tmp_path, config_path):
    runs = tmp_path / "runs"
    argv = ["--config", str(config_path), *fast_overrides(tiny_root, runs, "ddp")]
    context = mp.start_processes(worker, args=(2, free_port(), argv), nprocs=2,
                                 start_method="spawn", join=False)  # fmt: skip
    deadline = time.monotonic() + 180
    while not context.join(timeout=5):  # True once both have finished; raises if one failed
        if time.monotonic() > deadline:
            for process in context.processes:
                process.kill()
            pytest.fail("expected both processes to finish within 180 s, got still running "
                        "(a deadlock? every rank must call the same collectives)")  # fmt: skip
    run_dir = runs / "ddp"
    files = sorted(p.name for p in run_dir.iterdir())
    assert files == ["best.pt", "config.yaml", "history.csv", "last.pt", "run.json",
                     "summary.json"], f"only rank 0 writes, and no .tmp left: {files}"  # fmt: skip
    summary = (run_dir / "summary.json").read_text()
    assert '"world_size": 2' in summary and '"global_batch": 16' in summary
    state = load_checkpoint(run_dir / "last.pt")
    assert state["epoch"] == 3
