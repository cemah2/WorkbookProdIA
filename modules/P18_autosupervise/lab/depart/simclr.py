"""P18 lab · SimCLR on the TriVision training images, WITHOUT their labels (provided).

    python simclr.py --epochs 2 --out runs/smoke.pt          # smoke test (≈ 1 min)
    python simclr.py --out runs/simclr.pt                    # the lab's run (100 epochs)
    python simclr.py --width 64 --epochs 300 --batch-size 512 --out runs/simclr_big.pt  # Kaggle

It uses YOUR kata ``info_nce`` (P18.6), imported from ``../katas`` (the layout of
``mon_travail/P18_…/``) or from this folder.

At each step: a batch of B training images, two random views of each (``augment.py``),
the encoder (TriNet without its head) then the projector, and the InfoNCE loss on the 2B
projections. The labels of the training images are NEVER used to train. Every ``--monitor``
epochs, a k-NN classifier (YOUR kata ``knn_classify``, P18.9) on the representations measures
the validation accuracy, to WATCH the training (nothing is chosen from it).

The recipe (fixed before the runs, not tuned on the validation images): batches of 256
images (510 negatives per view), temperature 0.2, AdamW with a peak learning rate of 2e-3 and
a weight decay of 1e-4, linear warmup over 10 epochs then a cosine down to 0.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "katas"))

from augment import simclr_view  # noqa: E402
from contrastive import info_nce  # noqa: E402  (your kata P18.6)
from models import count, encoder, projector  # noqa: E402
from trivision_data import DEFAULT_DATA, load_cache, normalize, pick_device  # noqa: E402


@torch.no_grad()
def representations(
    enc: torch.nn.Module, images: torch.Tensor, batch_size: int = 512
) -> torch.Tensor:
    """The encoder's output for uint8 images, in eval mode (batch norm uses its statistics).

    Computed on the encoder's device, returned on the CPU.
    """
    was_training = enc.training
    enc.eval()
    device = next(enc.parameters()).device
    out = torch.cat(
        [
            enc(normalize(images[i : i + batch_size].to(device))).cpu()
            for i in range(0, len(images), batch_size)
        ]
    )
    enc.train(was_training)
    return out


def knn_monitor(enc, data) -> float:
    from evaluation import knn_classify  # noqa: PLC0415  (your kata P18.9)

    (x_train, y_train), (x_val, y_val) = data["train"], data["val"]
    pred = knn_classify(representations(enc, x_train), y_train, representations(enc, x_val))
    return float((pred == y_val).float().mean())


def lr_factor(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def main() -> None:  # noqa: PLR0915 (a script: one long, linear main)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--monitor", type=int, default=10, help="k-NN every N epochs (0: never)")
    parser.add_argument("--out", type=Path, default=Path("runs/simclr.pt"))
    parser.add_argument("--device", default="auto", help="auto (GPU if any), cpu or cuda")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    data = load_cache(args.data)
    images = data["train"][0].to(device)  # the labels data["train"][1] are not used to train
    enc = encoder(args.width).to(device)
    proj = projector(8 * args.width).to(device)
    params = list(enc.parameters()) + list(proj.parameters())
    print(
        f"encoder {count(enc):,} + projector {count(proj):,} parameters; "
        f"{len(images)} images; {device}"
    )
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(images) // args.batch_size
    total = steps_per_epoch * args.epochs
    warmup = min(args.warmup_epochs * steps_per_epoch, total)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, warmup, total))
    generator = torch.Generator().manual_seed(args.seed)
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        enc.train()
        proj.train()
        order = torch.randperm(len(images), generator=generator)
        losses = []
        for start in range(0, len(images) - args.batch_size + 1, args.batch_size):
            batch = images[order[start : start + args.batch_size].to(device)]
            v1, v2 = simclr_view(batch, generator), simclr_view(batch, generator)
            z = proj(enc(torch.cat([v1, v2])))  # one pass for both views: batch norm sees 2B
            loss = info_nce(z[: len(batch)], z[len(batch) :], temperature=args.temperature)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        row = {
            "epoch": epoch,
            "loss": sum(losses) / len(losses),
            "seconds": time.perf_counter() - started,
        }
        if args.monitor and (epoch % args.monitor == 0 or epoch == args.epochs):
            row["knn_val"] = knn_monitor(enc, data)
        history.append(row)
        knn = f", k-NN val {row['knn_val']:.1%}" if "knn_val" in row else ""
        print(f"epoch {epoch:3d}: loss {row['loss']:.3f}{knn} ({row['seconds']:.0f} s)", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    state = {k: v.cpu() for k, v in enc.state_dict().items()}
    torch.save(
        {"encoder": state, "width": args.width, "config": config, "history": history}, args.out
    )
    args.out.with_suffix(".json").write_text(
        json.dumps({"config": config, "history": history}, indent=1)
    )
    print(f"wrote {args.out} ({time.perf_counter() - started:.0f} s in all)")


if __name__ == "__main__":
    main()
