"""P18 lab · A miniature DINO on TriVision, and its collapse when a safeguard is removed (provided).

    python minidino.py                       # the full recipe: centering + sharpening
    python minidino.py --mode no-center      # without the center: one prototype wins
    python minidino.py --mode no-sharpen     # teacher as soft as the student: uniform outputs
    python minidino.py --epochs 2            # smoke test

It uses YOUR katas ``make_teacher``, ``ema_update``, ``momentum_schedule``, ``dino_loss`` and
``update_center`` (P18.7), and ``knn_classify`` (P18.9), imported from ``../katas`` or from
this folder.

The student is TriNet's encoder followed by a small DINO head (an MLP, a normalization, then a
linear layer to K = 128 "prototypes"); the teacher is its moving average and is never trained
by the optimizer. Two views of each image (``augment.py``); each view of the student must
match the teacher's distribution for the OTHER view. No negative pair anywhere. Simplified
from DINO (M. Caron et al., 2021): two views only (no multi-crop), a fixed teacher temperature.

Watched at every epoch, on 512 training images without augmentation (the teacher's
distributions ``p``, after centering and sharpening):
- the mean entropy of ``p`` per image: ln K = 4.85 if every distribution is uniform;
- the number of prototypes in use, ``exp(entropy of the mean of p)``: 1 if every image goes
  to the same prototype, up to K = 128 if they are spread evenly.
At the end: the k-NN accuracy of the student's representation (validation, as in simclr.py).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "katas"))

from augment import simclr_view  # noqa: E402
from models import encoder, projector  # noqa: E402
from simclr import knn_monitor  # noqa: E402
from teacher import (  # noqa: E402  (your kata P18.7)
    dino_loss,
    ema_update,
    make_teacher,
    momentum_schedule,
    update_center,
)
from trivision_data import DEFAULT_DATA, load_cache, normalize, pick_device  # noqa: E402

MODES = {  # (use the center?, teacher temperature)
    "full": (True, 0.04),
    "no-center": (False, 0.04),
    "no-sharpen": (True, 0.1),
}


class DinoNet(nn.Module):
    """Encoder, then DINO's head: MLP → L2 normalization → linear layer to K prototypes."""

    def __init__(self, width: int = 32, bottleneck: int = 64, prototypes: int = 128) -> None:
        super().__init__()
        self.encoder = encoder(width)
        self.mlp = projector(8 * width, hidden=256, dim_out=bottleneck)
        self.last = nn.Linear(bottleneck, prototypes, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.last(F.normalize(self.mlp(self.encoder(x)), dim=1))


@torch.no_grad()
def watch(
    teacher: nn.Module, images: torch.Tensor, center: torch.Tensor, teacher_temp: float
) -> tuple[float, float]:
    """(mean entropy per image, number of prototypes in use) of the teacher's distributions."""
    teacher.eval()
    p = F.softmax((teacher(normalize(images)) - center) / teacher_temp, dim=1)
    teacher.train()
    per_image = -(p * torch.log(p + 1e-12)).sum(dim=1).mean()
    mean_p = p.mean(dim=0)
    in_use = torch.exp(-(mean_p * torch.log(mean_p + 1e-12)).sum())
    return float(per_image), float(in_use)


def main() -> None:  # noqa: PLR0915 (a script: one long, linear main)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--mode", choices=sorted(MODES), default="full")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--base-momentum", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="auto", help="auto (GPU if any), cpu or cuda")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    use_center, teacher_temp = MODES[args.mode]
    data = load_cache(args.data)
    images = data["train"][0].to(device)  # no label is used to train
    watched = images[:: len(images) // 512][:512]
    student = DinoNet().to(device)
    teacher = make_teacher(student)
    center = torch.zeros(student.last.out_features, device=device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.04)
    steps_per_epoch = len(images) // args.batch_size
    total = steps_per_epoch * args.epochs
    generator = torch.Generator().manual_seed(args.seed)
    print(
        f"mode {args.mode}: center {use_center}, teacher temperature {teacher_temp}, "
        f"student temperature 0.1; {total} steps; ln K = {math.log(128):.2f}"
    )
    history, step, started = [], 0, time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(len(images), generator=generator)
        losses = []
        for start in range(0, len(images) - args.batch_size + 1, args.batch_size):
            batch = images[order[start : start + args.batch_size].to(device)]
            v1, v2 = simclr_view(batch, generator), simclr_view(batch, generator)
            s1, s2 = student(torch.cat([v1, v2])).chunk(2)
            with torch.no_grad():
                t1, t2 = teacher(torch.cat([v1, v2])).chunk(2)
            c = center if use_center else torch.zeros_like(center)
            loss = (
                dino_loss(s1, t2, c, 0.1, teacher_temp) + dino_loss(s2, t1, c, 0.1, teacher_temp)
            ) / 2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            ema_update(teacher, student, momentum_schedule(step, total, base=args.base_momentum))
            if use_center:
                center = update_center(center, torch.cat([t1, t2]), momentum=0.9)
            losses.append(loss.item())
            step += 1
        entropy, in_use = watch(
            teacher, watched, center if use_center else torch.zeros_like(center), teacher_temp
        )
        row = {
            "epoch": epoch,
            "loss": sum(losses) / len(losses),
            "entropy": entropy,
            "prototypes_in_use": in_use,
            "seconds": time.perf_counter() - started,
        }
        history.append(row)
        print(
            f"epoch {epoch:3d}: loss {row['loss']:.3f}, entropy per image {entropy:.2f}, "
            f"prototypes in use {in_use:6.1f} ({row['seconds']:.0f} s)",
            flush=True,
        )
    knn = knn_monitor(student.encoder, data)
    print(f"k-NN validation accuracy of the student's representation: {knn:.1%}")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"minidino_{args.mode}.json"
    path.write_text(json.dumps({"mode": args.mode, "knn_val": knn, "history": history}, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
