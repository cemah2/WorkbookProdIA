"""Provided: one process per device, launched by torchrun (P10 §3), or a single process."""

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class Dist:
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    local_world_size: int = 1
    device: torch.device = torch.device("cpu")
    backend: str | None = None  # None: a single process, no process group

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def setup(threads: int = 0) -> Dist:
    """Read torchrun's variables; start the process group; choose the device and the threads.

    Without torchrun (no RANK variable): a single process. ``threads`` = compute threads per
    process on the CPU; 0: the cores of the machine divided by its processes (P10 §3).
    """
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    if threads == 0:
        threads = max(1, (os.cpu_count() or 1) // local_world)
    torch.set_num_threads(threads)
    if "RANK" not in os.environ:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return Dist(device=device)
    local_rank = int(os.environ["LOCAL_RANK"])
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)  # one GPU per process, before NCCL starts
        backend, device = "nccl", torch.device("cuda", local_rank)
    else:
        backend, device = "gloo", torch.device("cpu")
    dist.init_process_group(backend)
    return Dist(dist.get_rank(), local_rank, dist.get_world_size(), local_world, device, backend)


def barrier(d: Dist) -> None:
    if d.backend is not None:
        dist.barrier()


def mean_over_ranks(value: float, d: Dist) -> float:
    """The mean of a number over all processes (every process must call it)."""
    if d.backend is None:
        return value
    tensor = torch.tensor([value], dtype=torch.float64, device=d.device)
    dist.all_reduce(tensor)
    return tensor.item() / d.world_size


def cleanup(d: Dist) -> None:
    if d.backend is not None:
        dist.barrier()
        dist.destroy_process_group()
