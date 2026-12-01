"""First contact with torchrun: who am I, how many are we, can we talk? (P10 lab, step B)

    torchrun --standalone --nproc-per-node 4 hello_dist.py

torchrun starts the processes and gives each one its identity in environment variables;
this script prints them, joins the process group (gloo on CPU, NCCL on GPU), and makes one
all-reduce: each rank contributes rank + 1, everybody receives the sum.
"""

import os
import socket

import torch
import torch.distributed as dist


def main() -> None:
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend)  # reads RANK, WORLD_SIZE, MASTER_ADDR, MASTER_PORT
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local_rank) if backend == "nccl" else torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(device)
    names = ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "OMP_NUM_THREADS")
    env = " ".join(f"{k}={os.environ.get(k)}" for k in names)
    value = torch.tensor([float(rank + 1)], device=device)
    dist.all_reduce(value)  # SUM by default, in place, on every rank
    print(f"[{socket.gethostname()}] rank {rank}/{world} ({backend}, {device}): {env}; "
          f"all_reduce -> {value.item():g}", flush=True)  # fmt: skip
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
