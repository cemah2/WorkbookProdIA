"""Train a small CNN on TriVision, and measure where the time goes (P09 lab, P09.12).

The starting configuration is the one of a first draft: JPEG decoded at every epoch, no
worker, float32, no compilation. Your job: profile it, find the bottleneck, change ONE
option at a time, measure, keep what helps. Every option is described by --help.

    python fast_train.py --help                         # every option and what it does
    python fast_train.py                                # the starting configuration
    python fast_train.py --profile                      # + a trace (trace.json) and a table
    python fast_train.py --data cache --workers 0       # one change, then measure again

Each run prints, per step (median over the measured steps): the time spent WAITING for the
data, the time spent COMPUTING (forward, backward, optimizer), and the images per second.
The first --warmup steps are not measured (warm caches; compilation with --compile).
"""

import argparse
import contextlib
import statistics
import time
from pathlib import Path

import data
import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile, record_function, schedule
from torch.utils.data import DataLoader


def conv_block(c_in: int, c_out: int, pool: bool = True) -> nn.Sequential:
    layers = [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU()]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


def trinet(width: int = 24, classes: int = 6) -> nn.Sequential:
    """A small CNN for 128x96 images: 220 254 parameters with width 24."""
    return nn.Sequential(
        nn.Conv2d(3, width, 3, stride=2, padding=1, bias=False),  # 128x96 -> 64x48
        nn.BatchNorm2d(width),
        nn.ReLU(),
        conv_block(width, 2 * width),  # -> 32x24
        conv_block(2 * width, 4 * width),  # -> 16x12
        conv_block(4 * width, 8 * width),  # -> 8x6
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8 * width, classes),
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=Path, default=Path("/data/trivision"),
                        help="folder of TriVision (images/, cache_128x96.pt)")  # fmt: skip
    parser.add_argument("--data", choices=["jpeg", "cache"], default="jpeg",
                        help="decode the JPEG at every epoch, or read cache_128x96.pt")  # fmt: skip
    parser.add_argument("--draft", action="store_true", help="JPEG: decode directly at 1/4 size")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader worker processes")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=1, help="passes over the training set")
    parser.add_argument("--threads", type=int, default=0, help="torch.set_num_threads (0: default)")
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"], default="fp32",
                        help="autocast type of the forward pass (fp16: + GradScaler)")  # fmt: skip
    parser.add_argument("--channels-last", action="store_true", help="NHWC memory layout")
    parser.add_argument("--compile", action="store_true", help="torch.compile the model")
    parser.add_argument("--drop-last", action="store_true", help="drop the last, smaller batch")
    parser.add_argument("--warmup", type=int, default=3, help="steps not measured")
    parser.add_argument("--profile", action="store_true", help="trace 3 steps into trace.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def make_loader(args: argparse.Namespace, part: str, shuffle: bool) -> DataLoader:
    if args.data == "jpeg":
        dataset = data.JpegImages(args.dest, part, (128, 96), draft=args.draft)
    else:
        dataset = data.CachedImages(args.dest / "cache_128x96.pt", part)
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                      num_workers=args.workers, persistent_workers=args.workers > 0,
                      drop_last=shuffle and args.drop_last,
                      pin_memory=args.device.startswith("cuda"),
                      generator=torch.Generator().manual_seed(args.seed))  # fmt: skip


def sync(device: torch.device) -> None:
    """Wait until the device has finished its work: the GPU computes asynchronously (§1)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def prepare(images: torch.Tensor, args: argparse.Namespace, device: torch.device) -> torch.Tensor:
    """uint8 batch -> normalized float batch on the device, randomly flipped left-right."""
    x = data.normalize(images.to(device, non_blocking=True))
    flip = torch.rand(len(x), 1, 1, 1, device=device) < 0.5  # the data augmentation
    x = torch.where(flip, x.flip(3), x)
    if args.channels_last:
        x = x.contiguous(memory_format=torch.channels_last)
    return x


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, args, device, autocast) -> float:
    model.eval()
    correct = total = 0
    for images, labels in loader:
        x = data.normalize(images.to(device))
        if args.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with autocast():
            correct += (model(x).argmax(1) == labels.to(device)).sum().item()
        total += len(labels)
    model.train()
    return correct / total


def main(argv: list[str] | None = None) -> None:  # noqa: PLR0915 (one linear story)
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model = trinet().to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[args.precision]

    def autocast():
        if dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=device.type, dtype=dtype)

    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
    step_fn = torch.compile(model) if args.compile else model
    train_loader = make_loader(args, "train", shuffle=True)
    # cosine decay of the learning rate over the whole training (workbookIA ch. 19, §19.8)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs * len(train_loader)
    )
    print(f"config: data={args.data}{' (draft)' if args.draft else ''} workers={args.workers} "
          f"batch={args.batch_size} threads={torch.get_num_threads()} precision={args.precision} "
          f"channels_last={args.channels_last} compile={args.compile} device={device}")  # fmt: skip

    tracer = contextlib.nullcontext()
    if args.profile:
        activities = [ProfilerActivity.CPU] + (
            [ProfilerActivity.CUDA] if device.type == "cuda" else []
        )
        tracer = profile(activities=activities,
                         schedule=schedule(wait=args.warmup, warmup=1, active=3, repeat=1),
                         on_trace_ready=lambda p: p.export_chrome_trace("trace.json"),
                         acc_events=True)  # fmt: skip
    waits, computes, losses, durations = [], [], [], []
    step = 0
    started = time.perf_counter()
    with tracer as prof:
        for epoch in range(args.epochs):
            batches = iter(train_loader)
            while True:
                t0 = time.perf_counter()
                with record_function("data"):
                    try:
                        images, labels = next(batches)
                    except StopIteration:
                        break
                    x, y = prepare(images, args, device), labels.to(device, non_blocking=True)
                t1 = time.perf_counter()
                with record_function("compute"):
                    with autocast():
                        loss = loss_fn(step_fn(x), y)
                    optimizer.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    losses.append(loss.item())  # .item() waits for the result: a sync point
                    sync(device)
                t2 = time.perf_counter()
                durations.append(t2 - t0)
                if step == 0:
                    print(f"first step: {t2 - t0:.2f} s")
                if step >= args.warmup:
                    waits.append(t1 - t0)
                    computes.append(t2 - t1)
                step += 1
                if prof is not None:
                    prof.step()
            print(f"epoch {epoch + 1}/{args.epochs}: {step} steps so far, mean loss of the "
                  f"epoch's last 10 steps {statistics.fmean(losses[-10:]):.3f}")  # fmt: skip
    total = time.perf_counter() - started
    wait, compute = statistics.median(waits) * 1e3, statistics.median(computes) * 1e3
    print(f"per step (median of {len(waits)}): data {wait:.1f} ms + compute {compute:.1f} ms = "
          f"{wait + compute:.1f} ms (data {wait / (wait + compute):.0%}); "
          f"{args.batch_size / (wait + compute) * 1e3:.0f} images/s")  # fmt: skip
    print(f"whole training: {total:.1f} s for {step} steps")
    slow = [(k, d) for k, d in enumerate(durations) if k > 0 and d > 3 * (wait + compute) / 1e3]
    if slow:
        print("slow steps (more than 3 times the median): "
              + ", ".join(f"step {k} {d:.2f} s" for k, d in slow))  # fmt: skip
    val_loader = make_loader(args, "val", shuffle=False)
    print(f"val accuracy: {evaluate(model, val_loader, args, device, autocast):.3f}")
    if args.profile:
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=12))
        print("trace: trace.json (open it in https://ui.perfetto.dev)")


if __name__ == "__main__":
    main()
