"""Train the TriVision CNN on several processes with DDP (P10 lab, steps C, D, F and G).

Launched by torchrun, one process per CPU group or per GPU:

    torchrun --standalone --nproc-per-node 2 train_ddp.py --epochs 3      # one machine
    torchrun --nnodes 2 --node-rank 0 --master-addr 192.168.1.52 \\
             --master-port 29500 --nproc-per-node 1 train_ddp.py          # two machines
    python train_ddp.py --epochs 3                                        # one process

Each rank: a copy of the model wrapped in DistributedDataParallel, its own part of every
epoch (DistributedSampler, set_epoch), the same optimizer steps. Rank 0 prints, evaluates
and saves (with YOUR katas P10.9 and P10.10: scaled_learning_rate, save_checkpoint).
--bench-comm only times training steps, with and without the gradient all-reduce.
"""

import argparse
import contextlib
import os
import statistics
import sys
import time
from pathlib import Path

import data
import torch
import torch.distributed as dist
import torchvision
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "katas"))  # your katas
from equivalence import scaled_learning_rate  # noqa: E402
from safe_save import save_checkpoint, unwrap  # noqa: E402


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
                         nn.ReLU(), nn.MaxPool2d(2))  # fmt: skip


def trinet(width: int = 24, classes: int = 6) -> nn.Sequential:
    """The CNN of P09 (220 254 parameters)."""
    w = width
    return nn.Sequential(
        nn.Conv2d(3, w, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(),
        conv_block(w, 2 * w), conv_block(2 * w, 4 * w), conv_block(4 * w, 8 * w),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8 * w, classes),
    )  # fmt: skip


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dest", type=Path, default=Path("/data/trivision"),
                   help="folder of cache_<size>.pt (data.py cache)")  # fmt: skip
    p.add_argument("--size", default="128x96", help="which cache: 128x96 or 256x192")
    p.add_argument("--model", choices=["trinet", "resnet18"], default="trinet")
    p.add_argument("--batch-size", type=int, default=64, help="examples PER RANK and step")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-3, help="AdamW lr tuned for --base-batch")
    p.add_argument("--base-batch", type=int, default=64, help="global batch the --lr was tuned for")
    p.add_argument("--scale-lr", choices=["none", "linear", "sqrt"], default="sqrt",
                   help="how the lr follows the global batch (your kata P10.9)")  # fmt: skip
    p.add_argument("--threads", type=int, default=0,
                   help="compute threads per rank (0: cores / local ranks)")  # fmt: skip
    p.add_argument("--amp", action="store_true", help="float16 autocast + GradScaler (GPU)")
    p.add_argument("--save", type=Path, help="checkpoint written by rank 0 at the end")
    p.add_argument("--bench-comm", type=int, default=0,
                   help="> 0: only time N steps with, then without, the all-reduce")  # fmt: skip
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def setup() -> tuple[int, int, int, torch.device]:
    """Join the process group if torchrun started us; return rank, world, local rank, device."""
    if "RANK" not in os.environ:  # plain `python train_ddp.py`: one process, no group
        return 0, 1, 0, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend)
    local_rank = int(os.environ["LOCAL_RANK"])
    if backend == "nccl":
        torch.cuda.set_device(local_rank)  # one GPU per process
        return dist.get_rank(), dist.get_world_size(), local_rank, torch.device("cuda", local_rank)
    return dist.get_rank(), dist.get_world_size(), local_rank, torch.device("cpu")


def mean_over_ranks(value: float, world: int, device: torch.device) -> float:
    if world == 1:
        return value
    t = torch.tensor([value], device=device)
    dist.all_reduce(t)
    return t.item() / world


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def bench_comm(model, loss_fn, optimizer, loader, args, device, rank, world) -> None:
    """Median step time with the gradient all-reduce, then without it (DDP's no_sync)."""

    def forever():  # as many batches as needed, epoch after epoch
        epoch = 0
        while True:
            loader.sampler.set_epoch(epoch)
            yield from loader
            epoch += 1

    batches = forever()
    no_sync = model.no_sync if world > 1 else contextlib.nullcontext
    timings = []
    for context in (contextlib.nullcontext, no_sync):
        times = []
        for step in range(args.bench_comm + 3):
            images, labels = next(batches)
            x, y = data.normalize(images.to(device)), labels.to(device)
            if world > 1:
                dist.barrier()  # all ranks start the step together
            sync(device)
            started = time.perf_counter()
            with context():
                loss = loss_fn(model(x), y)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
            optimizer.step()
            sync(device)
            if step >= 3:  # warm-up steps are not measured
                times.append(time.perf_counter() - started)
        timings.append(statistics.median(times) * 1e3)
    if rank == 0:
        with_, without = timings
        cost = with_ - without
        print(f"step with the all-reduce {with_:.1f} ms, without {without:.1f} ms: the gradient "
              f"exchange costs {cost:.1f} ms per step ({cost / with_:.0%})")  # fmt: skip


def train(model, loss_fn, optimizer, scheduler, scaler, loader, sampler, args, device, rank, world):
    step_times, started = [], time.perf_counter()
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)  # a new order at every epoch (P10.11)
        model.train()
        losses = []
        for images, labels in loader:
            t0 = time.perf_counter()
            x = data.normalize(images.to(device, non_blocking=True))
            y = labels.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=args.amp):
                loss = loss_fn(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()  # DDP all-reduces the gradients during this call
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(loss.detach())
            sync(device)
            step_times.append(time.perf_counter() - t0)
        epoch_loss = mean_over_ranks(torch.stack(losses).mean().item(), world, device)
        if rank == 0:
            print(f"epoch {epoch + 1}/{args.epochs}: train loss {epoch_loss:.3f} (mean over the "
                  f"{world} ranks)", flush=True)  # fmt: skip
    return statistics.median(step_times[3:] or step_times), time.perf_counter() - started


@torch.no_grad()
def evaluate(model, args, device) -> tuple[int, int]:
    val = data.CachedImages(args.dest / f"cache_{args.size}.pt", "val")
    net = unwrap(model).eval()
    correct = 0
    for images, labels in DataLoader(val, batch_size=256):
        predictions = net(data.normalize(images.to(device))).argmax(1).cpu()
        correct += (predictions == labels).sum().item()
    return correct, len(val)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rank, world, local_rank, device = setup()
    threads = args.threads or max(
        1, (os.cpu_count() or 1) // int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    )
    if device.type == "cpu":
        torch.set_num_threads(threads)
    torch.manual_seed(args.seed)  # the same initial weights everywhere (DDP broadcasts anyway)
    model = trinet() if args.model == "trinet" else torchvision.models.resnet18(num_classes=6)
    model = model.to(device)
    if world > 1:
        ids = [local_rank] if device.type == "cuda" else None
        model = DistributedDataParallel(model, device_ids=ids)
    global_batch = args.batch_size * world
    lr = scaled_learning_rate(args.lr, args.base_batch, global_batch, args.scale_lr)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    train_set = data.CachedImages(args.dest / f"cache_{args.size}.pt", "train")
    sampler = DistributedSampler(train_set, num_replicas=world, rank=rank, seed=args.seed)
    loader = DataLoader(train_set, batch_size=args.batch_size, sampler=sampler, drop_last=True,
                        pin_memory=device.type == "cuda")  # fmt: skip
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs * len(loader))
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp)
    loss_fn = nn.CrossEntropyLoss()
    if rank == 0:
        group = dist.get_backend() if world > 1 else "no group"
        cpu_threads = threads if device.type == "cpu" else "-"
        print(f"world {world} ({group}), device {device}, {cpu_threads} threads per rank; batch "
              f"{args.batch_size} per rank, global {global_batch}; lr {lr:.2e} ({args.scale_lr}); "
              f"{len(loader)} steps per epoch", flush=True)  # fmt: skip
    if args.bench_comm:
        bench_comm(model, loss_fn, optimizer, loader, args, device, rank, world)
    else:
        step, total = train(model, loss_fn, optimizer, scheduler, scaler, loader, sampler, args,
                            device, rank, world)  # fmt: skip
        if rank == 0:
            print(f"step {step * 1e3:.1f} ms (median), {global_batch / step:.0f} images/s for the "
                  f"{world} ranks together; whole training {total:.1f} s", flush=True)  # fmt: skip
            correct, total_val = evaluate(model, args, device)
            print(
                f"val accuracy {correct / total_val:.3f} (rank 0, {total_val} images)", flush=True
            )
        if args.save:
            state = {"model": unwrap(model).state_dict(), "epoch": args.epochs, "world": world}
            barrier = dist.barrier if world > 1 else (lambda: None)
            if save_checkpoint(state, args.save, rank=rank, barrier=barrier):
                print(f"checkpoint: {args.save} (written by rank 0 only)", flush=True)
    if world > 1:
        dist.barrier()  # nobody leaves while rank 0 evaluates
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
