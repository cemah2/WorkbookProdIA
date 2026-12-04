"""Prune the TriVision teacher by magnitude, measure what it costs and what it saves (step F).

    python prune_teacher.py --weights best.pt                           # the sweep
    python prune_teacher.py --weights best.pt --sparsity 0.5 --finetune 1 \\
        --export models/teacher_pruned.onnx                             # prune, tune, export

The sweep: for each sparsity, global then per layer, YOUR katas P11.11 (magnitude_masks,
apply_masks, sparsity_report) zero the smallest weights; we measure the validation accuracy,
the agreement with the unpruned model (YOUR kata P11.10, compare_outputs), the size of the
weights once compressed (gzip), and the latency of PyTorch for one image (YOUR kata P11.8).
"""

import argparse
import copy
import gzip
import io
import math
import sys
import time
from pathlib import Path

import data
import models
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "katas"))  # your katas
from bench import latency_profile  # noqa: E402
from parity import compare_outputs  # noqa: E402
from prune import apply_masks, magnitude_masks, sparsity_report  # noqa: E402


def logits_of(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(images[i : i + 64]) for i in range(0, len(images), 64)])


def gzip_mb(model: torch.nn.Module) -> float:
    """Size of the float32 weights once gzip-compressed: zeros compress, other values hardly."""
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return len(gzip.compress(buffer.getvalue(), compresslevel=6)) / 1e6


def latency_ms(model: torch.nn.Module, image: torch.Tensor) -> float:
    with torch.inference_mode():
        profile = latency_profile(lambda b: model(image), [1], warmup=5, iters=50)
    return profile[1]["p50_ms"]


def finetune(model: models.Deployable, masks: dict, cache: Path, epochs: int) -> None:
    """A few epochs of training at a small learning rate; the masks are applied again after
    every step, so that the pruned weights stay at 0."""
    part = data.CachedImages(cache, "train")
    generator = torch.Generator().manual_seed(0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(part), generator=generator)
        started, total = time.perf_counter(), 0.0
        for start in range(0, len(order) - 31, 32):
            batch = order[start : start + 32]
            images, labels = part.images[batch], part.labels[batch]
            flip = torch.rand(len(batch), generator=generator) < 0.5
            images = torch.where(flip.view(-1, 1, 1, 1), images.flip(-1), images)
            loss = F.cross_entropy(model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            apply_masks(model.net, masks)  # the masks were computed on model.net
            total += loss.detach().item()
        seconds = time.perf_counter() - started
        print(f"  fine-tuning epoch {epoch + 1}/{epochs}: train loss "
              f"{total / (len(order) // 32):.3f} in {seconds:.0f} s")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description="Magnitude pruning of the TriVision teacher")
    parser.add_argument("--weights", type=Path, required=True, help="your best.pt of PJ2")
    parser.add_argument("--cache", type=Path, default=Path("/data/trivision/cache_128x96.pt"))
    parser.add_argument("--sparsities", default="0.3,0.5,0.7,0.8,0.9")
    parser.add_argument("--sparsity", type=float, help="one sparsity (global), then --finetune")
    parser.add_argument("--finetune", type=int, default=0, help="epochs of fine-tuning")
    parser.add_argument("--export", type=Path, help="export the pruned model to this ONNX file")
    args = parser.parse_args()

    teacher = models.teacher(args.weights)
    images, labels = models.val_set(args.cache)
    reference = logits_of(teacher, images)
    print(f"unpruned: accuracy {float((reference.argmax(1) == labels).float().mean()):.3f}, "
          f"weights {gzip_mb(teacher):.1f} MB gzipped, "
          f"latency {latency_ms(teacher, images[:1]):.2f} ms (PyTorch, batch 1)")  # fmt: skip

    def measure(model: models.Deployable, label: str) -> None:
        out = logits_of(model, images)
        parity = compare_outputs(reference, out)
        zeros = sparsity_report(model.net)["total"]
        print(f"{label:22} zeros {zeros:.3f} | accuracy "
              f"{float((out.argmax(1) == labels).float().mean()):.3f} | agreement "
              f"{parity['agreement']:.3f} | {gzip_mb(model):.1f} MB gzipped | "
              f"{latency_ms(model, images[:1]):.2f} ms")  # fmt: skip

    if args.sparsity is None:
        for scope in ("global", "layer"):
            for sparsity in (float(s) for s in args.sparsities.split(",")):
                pruned = copy.deepcopy(teacher)
                apply_masks(pruned.net, magnitude_masks(pruned.net, sparsity, scope=scope))
                measure(pruned, f"{scope} {sparsity:.0%}")
            report = sparsity_report(pruned.net)
            layers = [(k, v) for k, v in report.items() if k != "total"]
            emptiest = sorted(layers, key=lambda kv: -kv[1])[:3]
            print(f"  {scope} {sparsity:.0%}, emptiest layers: "
                  + ", ".join(f"{k} {v:.2f}" for k, v in emptiest))  # fmt: skip
        return

    pruned = copy.deepcopy(teacher)
    masks = magnitude_masks(pruned.net, args.sparsity, scope="global")
    apply_masks(pruned.net, masks)
    measure(pruned, f"global {args.sparsity:.0%}")
    if args.finetune:
        finetune(pruned, masks, args.cache, args.finetune)
        measure(pruned, f"+ {args.finetune} epoch(s) tuned")
    if args.export:
        from export import describe, export_onnx  # noqa: PLC0415

        export_onnx(pruned, args.export)
        describe(args.export)
    if not math.isclose(sparsity_report(pruned.net)["total"], args.sparsity, abs_tol=0.01):
        print("warning: the sparsity changed during fine-tuning")


if __name__ == "__main__":
    main()
