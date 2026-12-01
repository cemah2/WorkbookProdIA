"""Mixed precision on a GPU: speed, memory, accuracy (P09 lab, step H, 🚀 Kaggle T4).

Prepare the data in the notebook (lab, step G), then:

    python gpu_bench.py --dest /kaggle/working/trivision                   # speed of each mode
    python gpu_bench.py --dest /kaggle/working/trivision --epochs 10       # + accuracy

Model: ResNet-18 (torchvision, 11.2 M parameters, not pretrained), images 256x192, AdamW.
The whole training set is copied ONCE to the GPU, as uint8 (260 MB): no DataLoader, the GPU
never waits for the CPU. Modes (autocast type of the forward pass):
- fp32          float32 everywhere;
- fp16          float16 autocast + GradScaler (the loss scaling of the course, §3);
- fp16-noscale  float16 autocast WITHOUT GradScaler (to count the gradients lost);
- bf16          bfloat16 autocast: native on Ampere and later (L4), emulated on a T4.
This script has its own timer (the one of kata P09.7: warm up, synchronize, median).
"""

import argparse
import contextlib
import math
import statistics
import time
from pathlib import Path

import torch
import torchvision
from torch import nn

MEAN = (0.6718, 0.6392, 0.6049)  # TriVision training images (data.py; same at 256x192 +- 0.003)
STD = (0.2044, 0.2045, 0.2271)
DTYPES = {
    "fp32": None,
    "fp16": torch.float16,
    "fp16-noscale": torch.float16,
    "bf16": torch.bfloat16,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=Path, default=Path("/kaggle/working/trivision"))
    parser.add_argument("--size", default="256x192", help="cache_<size>.pt made by data.py")
    parser.add_argument(
        "--modes", nargs="+", choices=list(DTYPES), default=["fp32", "fp16", "fp16-noscale", "bf16"]
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--steps", type=int, default=30, help="measured steps per mode")
    parser.add_argument("--epochs", type=int, default=0, help="> 0: also train fp32 and fp16")
    parser.add_argument("--channels-last", action="store_true")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Trainer:
    """One model, its optimizer and one precision mode."""

    def __init__(
        self, mode: str, args: argparse.Namespace, device: torch.device, lr_steps: int = 0
    ):
        torch.manual_seed(0)
        self.model = torchvision.models.resnet18(num_classes=6).to(device)
        self.memory_format = torch.channels_last if args.channels_last else torch.contiguous_format
        self.model = self.model.to(memory_format=self.memory_format)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-3, weight_decay=0.05)
        self.scheduler = None
        if lr_steps:  # cosine decay over the whole training (workbookIA ch. 19, §19.8)
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, lr_steps)
        self.dtype = DTYPES[mode]
        self.scaler = torch.amp.GradScaler(device.type, enabled=mode == "fp16")
        self.device = device
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    def autocast(self):
        if self.dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.dtype)

    def inputs(self, images: torch.Tensor, train: bool) -> torch.Tensor:
        x = (images.float() / 255 - self.mean) / self.std
        if train:  # random left-right flip, on the GPU
            flip = torch.rand(len(x), 1, 1, 1, device=x.device) < 0.5
            x = torch.where(flip, x.flip(3), x)
        return x.contiguous(memory_format=self.memory_format)

    def step(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        with self.autocast():
            loss = nn.functional.cross_entropy(self.model(self.inputs(images, True)), labels)
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if self.scheduler is not None:
            self.scheduler.step()
        return loss.detach()  # no .item(): it would wait for the GPU (a hidden synchronization)

    def zero_gradients(self) -> float:
        """Fraction of the gradient entries exactly equal to zero (underflow, §3)."""
        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        return sum((g == 0).sum().item() for g in grads) / sum(g.numel() for g in grads)

    @torch.no_grad()
    def accuracy(self, images: torch.Tensor, labels: torch.Tensor) -> float:
        self.model.eval()
        correct = 0
        for k in range(0, len(labels), 256):
            with self.autocast():
                logits = self.model(self.inputs(images[k : k + 256], False))
            correct += (logits.argmax(1) == labels[k : k + 256]).sum().item()
        self.model.train()
        return correct / len(labels)


def batches(n: int, batch_size: int, device: torch.device, generator: torch.Generator):
    while True:
        order = torch.randperm(n, generator=generator).to(device)
        for k in range(0, n - batch_size + 1, batch_size):  # full batches only
            yield order[k : k + batch_size]


def bench(mode: str, args, device, images, labels) -> dict:
    trainer = Trainer(mode, args, device)
    indices = batches(len(labels), args.batch_size, device, torch.Generator().manual_seed(0))
    for _ in range(args.warmup):
        idx = next(indices)
        trainer.step(images[idx], labels[idx])
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    synced, unsynced = [], []
    for _ in range(args.steps):
        idx = next(indices)
        t0 = time.perf_counter()
        trainer.step(images[idx], labels[idx])
        t1 = time.perf_counter()  # what a timer WITHOUT synchronization reads
        sync(device)
        t2 = time.perf_counter()
        unsynced.append(t1 - t0)
        synced.append(t2 - t0)
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else math.nan
    return {
        "ms": statistics.median(synced) * 1e3,
        "unsynced_ms": statistics.median(unsynced) * 1e3,
        "peak_mib": peak,
        "zeros": trainer.zero_gradients(),
        "scale": trainer.scaler.get_scale() if trainer.scaler.is_enabled() else None,
    }


def train(mode: str, args, device, data) -> tuple[float, float, float]:
    """Train for --epochs, return (validation accuracy, last loss, seconds)."""
    images, labels = data["train"]
    steps_per_epoch = len(labels) // args.batch_size
    trainer = Trainer(mode, args, device, lr_steps=args.epochs * steps_per_epoch)
    indices = batches(len(labels), args.batch_size, device, torch.Generator().manual_seed(1))
    sync(device)
    started = time.perf_counter()
    for _ in range(args.epochs * steps_per_epoch):
        idx = next(indices)
        loss = trainer.step(images[idx], labels[idx])
    sync(device)
    seconds = time.perf_counter() - started
    return trainer.accuracy(*data["val"]), loss.item(), seconds


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device(args.device)
    print(f"torch {torch.__version__}, device {device}", end="")
    if device.type == "cuda":
        major, minor = torch.cuda.get_device_capability(device)
        try:
            native = torch.cuda.is_bf16_supported(including_emulation=False)
        except (
            TypeError
        ):  # older PyTorch: no such argument; native bf16 means Ampere (8.0) or later
            native = major >= 8
        print(f": {torch.cuda.get_device_name(device)}, compute capability {major}.{minor}; "
              f"bf16 supported: {torch.cuda.is_bf16_supported()}, natively: {native}")  # fmt: skip
    else:
        print()
    cache = torch.load(args.dest / f"cache_{args.size}.pt")
    data = {
        p: (cache[p]["images"].to(device), cache[p]["labels"].to(device)) for p in ("train", "val")
    }
    images, labels = data["train"]
    print(
        f"train images on the device: {tuple(images.shape)} uint8, {images.nbytes / 2**20:.0f} MiB"
    )
    print(f"{'mode':13s} {'ms/step':>8s} {'images/s':>9s} {'no-sync ms':>10s} {'peak MiB':>9s} "
          f"{'zero grads':>11s} {'scale':>8s}")  # fmt: skip
    for mode in args.modes:
        r = bench(mode, args, device, images, labels)
        scale = f"{r['scale']:.0f}" if r["scale"] is not None else "-"
        speed = args.batch_size / r["ms"] * 1e3
        print(f"{mode:13s} {r['ms']:8.1f} {speed:9.0f} {r['unsynced_ms']:10.1f} "
              f"{r['peak_mib']:9.0f} {r['zeros']:11.2e} {scale:>8s}")  # fmt: skip
    if args.epochs:
        for mode in ("fp32", "fp16"):
            accuracy, loss, seconds = train(mode, args, device, data)
            print(f"{mode}: {args.epochs} epochs in {seconds:.1f} s, last loss {loss:.3f}, "
                  f"val accuracy {accuracy:.3f}")  # fmt: skip


if __name__ == "__main__":
    main()
