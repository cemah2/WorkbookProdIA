"""What does each rank keep in memory: DDP against FSDP (P10 lab, step E).

    torchrun --standalone --nproc-per-node 2 fsdp_demo.py
    torchrun --standalone --nproc-per-node 4 fsdp_demo.py

The same MLP (4 linear layers of 2048 x 2048, 16.8 M parameters) is trained for one step
with AdamW, wrapped either in DistributedDataParallel (every rank keeps everything) or in
FSDP2 (``fully_shard``: every rank keeps 1/N of the parameters, of their gradients and of
the optimizer states). Each rank then counts the bytes it really holds.
"""

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.fsdp import fully_shard
from torch.nn.parallel import DistributedDataParallel

MB = 1e6


def local(t: torch.Tensor) -> torch.Tensor:
    """The part of a tensor stored on this rank (a DTensor keeps only its shard)."""
    return t.to_local() if hasattr(t, "to_local") else t


def held_bytes(model: nn.Module, optimizer: torch.optim.Optimizer) -> tuple[float, float, float]:
    params = sum(local(p).nbytes for p in model.parameters())
    grads = sum(local(p.grad).nbytes for p in model.parameters() if p.grad is not None)
    states = sum(local(v).nbytes for s in optimizer.state.values() for v in s.values()
                 if isinstance(v, torch.Tensor) and v.dim() > 0)  # fmt: skip
    return params / MB, grads / MB, states / MB


def build() -> nn.Module:
    torch.manual_seed(0)
    return nn.Sequential(*[nn.Linear(2048, 2048) for _ in range(4)])


def one_step(model: nn.Module) -> tuple[torch.optim.Optimizer, float]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    torch.manual_seed(1)  # the same batch on every rank: the losses must agree
    loss = model(torch.randn(16, 2048)).pow(2).mean()
    loss.backward()
    optimizer.step()
    return optimizer, loss.item()


def main() -> None:
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.set_num_threads(1)
    ddp = DistributedDataParallel(build())
    ddp_opt, ddp_loss = one_step(ddp)
    fsdp = build()
    for layer in fsdp:  # bottom-up: each layer is its own shard group, then the root
        fully_shard(layer)
    fully_shard(fsdp)
    fsdp_opt, fsdp_loss = one_step(fsdp)
    for name, (model, opt, loss) in {
        "DDP": (ddp, ddp_opt, ddp_loss),
        "FSDP": (fsdp, fsdp_opt, fsdp_loss),
    }.items():
        p, g, s = held_bytes(model, opt)
        line = f"rank {rank}/{world} {name:4s}: parameters {p:6.1f} MB, gradients {g:6.1f} MB, "
        line += f"AdamW states {s:6.1f} MB, total {p + g + s:6.1f} MB; loss {loss:.6f}"
        print(line, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
