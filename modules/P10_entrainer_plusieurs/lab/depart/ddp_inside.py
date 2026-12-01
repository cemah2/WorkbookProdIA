"""What does DistributedDataParallel do to your model? Three observations (P10 lab, step B).

    torchrun --standalone --nproc-per-node 2 ddp_inside.py

1. At construction, DDP copies the weights of rank 0 to every other rank (a broadcast).
2. During backward, DDP averages the gradients of the ranks (an all-reduce, then / N).
3. The wrapped model's state_dict has keys prefixed with "module.": a plain model
   cannot load it as is.
"""

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel


def in_turn(message: str) -> None:
    """Print rank by rank (without this, the lines of the ranks can mix)."""
    for r in range(dist.get_world_size()):
        if r == dist.get_rank():
            print(message, flush=True)
        dist.barrier()


def main() -> None:
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.set_num_threads(1)

    torch.manual_seed(rank)  # on purpose: DIFFERENT initial weights on each rank
    net = nn.Linear(4, 1)
    before = net.weight[0, 0].item()
    ddp = DistributedDataParallel(net)  # broadcasts rank 0's parameters and buffers
    after = net.weight[0, 0].item()
    in_turn(f"rank {rank}: weight before DDP {before:+.4f}, after {after:+.4f}")

    torch.manual_seed(100 + rank)  # each rank its own batch, as with a DistributedSampler
    x = torch.randn(8, 4)
    alone = nn.Linear(4, 1)
    alone.load_state_dict(net.state_dict())  # same weights, no DDP
    alone(x).pow(2).mean().backward()
    ddp(x).pow(2).mean().backward()  # DDP all-reduces the gradients during this call
    without, with_ = alone.weight.grad[0, 0].item(), net.weight.grad[0, 0].item()
    in_turn(f"rank {rank}: gradient without DDP {without:+.4f}, with DDP {with_:+.4f} "
            f"(mean over the {world} ranks)")  # fmt: skip

    if rank == 0:
        print("keys of the DDP state_dict:", list(ddp.state_dict()), flush=True)
        try:
            nn.Linear(4, 1).load_state_dict(ddp.state_dict())
        except RuntimeError as error:
            print("RuntimeError:", str(error).replace("\n", " "), flush=True)
        nn.Linear(4, 1).load_state_dict(ddp.module.state_dict())
        print("ddp.module.state_dict() loads into a plain model: OK", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
