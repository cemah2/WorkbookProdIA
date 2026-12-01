"""Where does the memory of a training go? (P09 lab, step F)

Uses YOUR katas: memory (P09.9) to count, accumulation (P09.10) to split a batch, and
benchmark (P09.7) to time.

    python memory_probe.py                       # the CNN of fast_train.py
    python memory_probe.py --model resnet18      # a bigger CNN (torchvision), 11.2 M parameters

1. Parameters, gradients, optimizer states: your estimate, then what a real AdamW keeps.
2. Activations saved for the backward pass, for several batch sizes.
3. Activation checkpointing: fewer saved activations, a longer step.
4. Gradient accumulation: the activations of a micro-batch only.
"""

import argparse
import sys
from pathlib import Path

import torch
import torchvision
from fast_train import trinet
from torch import nn
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "katas"))  # your katas
from accumulation import train_step_accumulated  # noqa: E402
from memory import (  # noqa: E402
    estimate_training_bytes,
    optimizer_state_bytes,
    parameter_bytes,
    saved_activation_bytes,
)
from timer import benchmark  # noqa: E402

MB = 1e6


def build(name: str) -> nn.Module:
    torch.manual_seed(0)
    return trinet() if name == "trinet" else torchvision.models.resnet18(num_classes=6)


class Checkpointed(nn.Module):
    """Run ``inner`` without saving its activations; recompute them during backward."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return checkpoint(self.inner, x, use_reentrant=False)


def with_checkpoints(model: nn.Module) -> nn.Module:
    """Wrap every nn.Sequential child of the model (the blocks of both CNNs) in Checkpointed."""
    for name, child in model.named_children():
        if isinstance(child, nn.Sequential):
            setattr(model, name, Checkpointed(child))
    return model


def step_time(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    def step() -> None:
        model.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(x), y).backward()

    return benchmark(step, warmup=1, repeats=5)["median"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=["trinet", "resnet18"], default="trinet")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[16, 32, 64, 128])
    args = parser.parse_args()
    shape = (3, 96, 128)  # TriVision at 128x96

    print("1. Parameters, gradients, optimizer states (float32, AdamW)")
    model = build(args.model)
    n_params = sum(p.numel() for p in model.parameters())
    estimate = estimate_training_bytes(n_params, "adamw")
    parts = ", ".join(f"{k} {v / MB:.2f} MB" for k, v in estimate.items())
    print(f"   {n_params:,} parameters; your estimate: {parts}")
    optimizer = torch.optim.AdamW(model.parameters())
    x, y = torch.randn(8, *shape), torch.randint(0, 6, (8,))
    nn.functional.cross_entropy(model(x), y).backward()
    optimizer.step()
    gradients = sum(p.grad.nbytes for p in model.parameters())
    states = optimizer_state_bytes(optimizer)
    print(f"   measured after one step: parameters {parameter_bytes(model) / MB:.2f} MB, gradients "
          f"{gradients / MB:.2f} MB, optimizer {states / MB:.2f} MB")  # fmt: skip

    print("2. Activations saved for the backward pass")
    fixed = estimate["total"]
    for batch in args.batch_sizes:
        x = torch.randn(batch, *shape)
        saved = saved_activation_bytes(model, lambda x=x: model(x))
        print(f"   batch {batch:4d}: {saved / MB:8.1f} MB, {saved / fixed:5.1f} times parameters + "
              f"gradients + optimizer")  # fmt: skip

    print("3. Activation checkpointing")
    batch = args.batch_sizes[-1]
    x, y = torch.randn(batch, *shape), torch.randint(0, 6, (batch,))
    plain, light = build(args.model), with_checkpoints(build(args.model))
    for name, net in (("without", plain), ("with", light)):
        saved = saved_activation_bytes(net, lambda net=net: net(x))
        print(f"   {name:7s} checkpointing, batch {batch}: saved {saved / MB:7.1f} MB, "
              f"step (forward + backward) {step_time(net, x, y) * 1e3:6.0f} ms")  # fmt: skip
    counts = []
    for net in (build(args.model), with_checkpoints(build(args.model))):  # fresh models
        nn.functional.cross_entropy(net(x), y).backward()  # ONE training step
        inner = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)][-1]  # in a block
        counts.append(inner.num_batches_tracked.item())
    print(f"   after one step, a BatchNorm layer of a block has counted {counts[0]} batch without "
          f"checkpointing, {counts[1]} with")  # fmt: skip

    print("4. Gradient accumulation")
    micro = batch // 4
    full = saved_activation_bytes(plain, lambda: plain(x))
    # clone(): x[:micro] alone is a VIEW of x, whose whole storage your kata would count
    small = x[:micro].clone()
    part = saved_activation_bytes(plain, lambda: plain(small))
    print(f"   one batch of {batch}: {full / MB:.1f} MB saved; one micro-batch of {micro}: "
          f"{part / MB:.1f} MB")  # fmt: skip
    for name, size in (("one batch", batch), ("4 micro-batches", micro)):
        model = build(args.model)
        opt = torch.optim.SGD(model.parameters(), lr=0.01)
        loss_fn = nn.CrossEntropyLoss()

        def step(m=model, o=opt, s=size, f=loss_fn) -> None:
            train_step_accumulated(m, o, f, x, y, s)

        seconds = benchmark(step, warmup=1, repeats=5)["median"]
        print(f"   {name:16s} of {batch} images: {seconds * 1e3:6.0f} ms per optimizer step")


if __name__ == "__main__":
    main()
