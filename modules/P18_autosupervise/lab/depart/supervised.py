"""P18 lab · Supervised training on a fraction of the labels, from scratch or fine-tuned (provided).

    python supervised.py --fraction 0.1                          # TriNet from scratch, 10 %
    python supervised.py --fraction 0.1 --init runs/simclr.pt    # fine-tune the SimCLR encoder

The whole network (encoder + linear head) learns on the labeled subset only
(``label_subset``, seed 0, the same subset as ``evaluate.py``). The recipe is the one of P16
(AdamW, weight decay 0.05, linear warmup over 10 % of the steps then a cosine, gradient
clipping at norm 1, a gentle crop and a mirror), with a FIXED budget of 800 steps whatever the
number of labels (batches of 64 images, 32 below 640 labeled images): a smaller subset is seen
more often, not for less time. Peak learning rate: 3e-3 from scratch, 1e-3 when fine-tuning a
pre-trained encoder (a pre-trained network is moved more gently; fixed before the runs).

The validation accuracy of the final model is printed and appended to ``--results``.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from augment import supervised_view  # noqa: E402
from models import classifier  # noqa: E402
from trivision_data import (  # noqa: E402
    DEFAULT_DATA,
    label_subset,
    load_cache,
    normalize,
    pick_device,
)


@torch.no_grad()
def accuracy(model: torch.nn.Module, images: torch.Tensor, labels: torch.Tensor) -> float:
    model.eval()
    device = next(model.parameters()).device
    pred = torch.cat(
        [
            model(normalize(images[i : i + 512].to(device))).argmax(1).cpu()
            for i in range(0, len(images), 512)
        ]
    )
    return float((pred == labels.cpu()).float().mean())


def main() -> None:  # noqa: PLR0915 (a script: one long, linear main)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--init", type=Path, help="a SimCLR checkpoint: fine-tune its encoder")
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument(
        "--lr", type=float, help="peak learning rate (default 3e-3, 1e-3 with --init)"
    )
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", help="the name in the results")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--results", type=Path, default=Path("runs/results.jsonl"))
    parser.add_argument("--device", default="auto", help="auto (GPU if any), cpu or cuda")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    data = load_cache(args.data)
    ids = label_subset(data["train"][1], args.fraction)
    images, labels = data["train"][0][ids].to(device), data["train"][1][ids].to(device)
    width = args.width
    if args.init is not None:
        saved = torch.load(args.init, weights_only=True)
        width = saved["width"]
    model = classifier(width)
    if args.init is not None:
        model[0].load_state_dict(saved["encoder"])  # the head stays random
    model = model.to(device)
    lr = args.lr or (1e-3 if args.init is not None else 3e-3)
    batch_size = 64 if len(ids) >= 640 else 32
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    warmup = args.steps // 10

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    generator = torch.Generator().manual_seed(args.seed)
    started, step, order, position = time.perf_counter(), 0, torch.empty(0, dtype=torch.long), 0
    model.train()
    while step < args.steps:
        if position + batch_size > len(order):  # a new epoch over the labeled subset
            order, position = torch.randperm(len(images), generator=generator), 0
        batch = order[position : position + batch_size].to(device)
        position += batch_size
        loss = F.cross_entropy(model(supervised_view(images[batch], generator)), labels[batch])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        step += 1
    train_acc = accuracy(model, images, labels)
    val_acc = accuracy(model, *data["val"])
    method = "fine-tuning" if args.init is not None else "scratch"
    name = args.name or (f"{args.init.stem} + fine-tuning" if args.init else "supervised TriNet")
    seconds = time.perf_counter() - started
    row = {
        "representation": name,
        "method": method,
        "fraction": args.fraction,
        "labeled": len(ids),
        "train_acc": train_acc,
        "finetune_val": val_acc,
        "lr": lr,
        "steps": args.steps,
        "seconds": round(seconds, 1),
    }
    print(
        f"{name:22s} {args.fraction:5.0%} labels ({len(ids):4d} images), {method}: train "
        f"{train_acc:6.1%}, validation {val_acc:6.1%}  [{seconds:.0f} s]"
    )
    args.results.parent.mkdir(parents=True, exist_ok=True)
    with open(args.results, "a") as handle:
        handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
