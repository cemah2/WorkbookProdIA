"""Train the small CNN alone, or distilled from the ResNet-18 teacher (P11 lab, step G).

    python train_student.py --mode plain --out students/trinet_plain.pt
    python train_student.py --mode kd --teacher best.pt --out students/trinet_kd.pt
    python export.py --kind student --weights students/trinet_kd.pt --out models/student_kd.onnx

The same recipe for both: trinet (220 254 parameters), 15 epochs, AdamW (lr 3e-3, weight
decay 0.05), one epoch of warmup then a cosine decay, batches of 32, random flips and shifts
of up to 8 pixels, seed 0. Only the loss changes:
- ``plain``: the cross-entropy with the labels;
- ``kd``: YOUR kata P11.9, ``distillation_loss(student, teacher, labels, temperature,
  alpha)``, the teacher's logits computed on the SAME augmented batch, without gradient.
The weights of the LAST epoch are saved (no choice on the validation set).
"""

import argparse
import math
import sys
import time
from pathlib import Path

import data
import models
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "katas"))  # your katas
from distill import distillation_loss  # noqa: E402


def augment(images: torch.Tensor, generator: torch.Generator, shift: int = 8) -> torch.Tensor:
    """Random left-right flip (one image in two) and shift of up to ``shift`` pixels."""
    n = len(images)
    flip = torch.rand(n, generator=generator) < 0.5
    images = torch.where(flip.view(-1, 1, 1, 1), images.flip(-1), images)
    padded = F.pad(images, (shift, shift, shift, shift), mode="replicate")
    dy, dx = torch.randint(0, 2 * shift + 1, (2, n), generator=generator)
    h, w = images.shape[-2:]
    return torch.stack([padded[i, :, dy[i] : dy[i] + h, dx[i] : dx[i] + w] for i in range(n)])


def accuracy(model: torch.nn.Module, images: torch.Tensor, labels: torch.Tensor) -> float:
    model.eval()
    with torch.inference_mode():
        predictions = torch.cat([model(images[i : i + 128]).argmax(1)
                                 for i in range(0, len(images), 128)])  # fmt: skip
    return float((predictions == labels).float().mean())


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the student, alone or distilled")
    parser.add_argument("--mode", choices=["plain", "kd"], required=True)
    parser.add_argument("--teacher", type=Path, help="your best.pt of PJ2 (for --mode kd)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("/data/trivision/cache_128x96.pt"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--temperature", type=float, default=4.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    args = parser.parse_args()
    if args.mode == "kd" and args.teacher is None:
        sys.exit("--mode kd needs --teacher (your best.pt of PJ2)")

    torch.manual_seed(0)
    student = models.student()
    teacher = models.teacher(args.teacher) if args.mode == "kd" else None
    train = data.CachedImages(args.cache, "train")
    val_images, val_labels = models.val_set(args.cache)
    steps_per_epoch = len(train) // 32
    total, warmup = args.epochs * steps_per_epoch, steps_per_epoch
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.05)

    def factor(step: int) -> float:  # linear warmup, then cosine down to 0
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    generator = torch.Generator().manual_seed(0)
    print(f"student: trinet, {models.count_parameters(student):,} parameters; mode {args.mode}"
          + (f" (T={args.temperature}, alpha={args.alpha})" if teacher else ""))  # fmt: skip
    for epoch in range(args.epochs):
        student.train()
        order = torch.randperm(len(train), generator=generator)
        started, running = time.perf_counter(), 0.0
        for step in range(steps_per_epoch):
            batch = order[step * 32 : (step + 1) * 32]
            images = augment(train.images[batch], generator)
            labels = train.labels[batch]
            logits = student(images)
            if teacher is None:
                loss = F.cross_entropy(logits, labels)
            else:
                with torch.inference_mode():
                    teacher_logits = teacher(images)
                loss = distillation_loss(
                    logits, teacher_logits.clone(), labels,
                    temperature=args.temperature, alpha=args.alpha,
                )  # fmt: skip
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += loss.detach().item()
        seconds = time.perf_counter() - started
        val = accuracy(student, val_images, val_labels)
        print(f"epoch {epoch + 1}/{args.epochs}: loss {running / steps_per_epoch:.3f} | "
              f"val acc {val:.3f} | {seconds:.1f} s", flush=True)  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(student.net.state_dict(), args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
