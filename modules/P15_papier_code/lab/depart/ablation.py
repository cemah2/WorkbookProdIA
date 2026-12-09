"""P15 lab · Reproduce an ablation table at small scale (P15.13), with YOUR katas P15.7 to P15.9.

The table to reproduce: Bag of Tricks (He et al. 2019, arXiv 1812.01187), Table 6, which
stacks training refinements one by one. Our version, on a CIFAR-10 subset with the ResNet-20
of He et al. 2016 §4.2 (cifar_resnet.py), four cumulative rows:

    baseline   the CIFAR recipe of the ResNet paper: SGD, lr 0.1, momentum 0.9, weight decay
               1e-4, batch 128, lr divided by 10 at 50 % and 75 % of the training ("32k and
               48k iterations, terminate at 64k"), pad-4 random crop and horizontal flip
    cosine     + linear warmup (1 epoch) and cosine decay   (your WarmupCosineLR, P15.9)
    smoothing  + label smoothing, epsilon = 0.1             (your label_smoothing_…, P15.7)
    mixup      + mixup, alpha = 0.2                         (your sample_mixup, mix, …, P15.8)

    python ablation.py                     # fast mode: 4 rows × seed 0 (1000 images per class,
                                           # 15 epochs; see 03_lab.md for the time)
    python ablation.py --seeds 0 1 2       # complete mode: 3 seeds, needed for a conclusion
    python ablation.py --rows baseline --seeds 0          # one run
    python ablation.py --report            # print the table from results/runs.jsonl
    python ablation.py --per-class 5000 --epochs 60 --device cuda     # 🚀 Kaggle

Every finished run is appended to ``results/runs.jsonl``; a run already there (same row,
seed and settings) is skipped, so you can stop with Ctrl+C and start again.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "katas"))  # your katas
sys.path.insert(0, str(HERE))

from cifar10 import load_cifar10, stratified_subset  # noqa: E402
from cifar_resnet import resnet20  # noqa: E402
from schedule import WarmupCosineLR  # noqa: E402  (P15.9)
from tricks import label_smoothing_cross_entropy, mix, mixup_loss, sample_mixup  # noqa: E402

ROWS = ("baseline", "cosine", "smoothing", "mixup")
# Table 6 of Bag of Tricks, ResNet-50-D on ImageNet, top-1 (%): the gain of each row over the
# previous one ("+ mixup w/o distill" compared with "+ label smoothing").
PAPER_TOP1 = {"baseline": 77.16, "cosine": 77.91, "smoothing": 78.31, "mixup": 79.15}


def settings_of(args: argparse.Namespace) -> dict:
    """The settings shared by every run of a table (they identify a run with its row and seed)."""
    return {
        "per_class": args.per_class,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "warmup_epochs": args.warmup_epochs,
        "epsilon": args.epsilon,
        "mixup_alpha": args.mixup_alpha,
    }


def augment(batch: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Pad 4 pixels with zeros, crop a random 32×32 window, flip half of the images (uint8)."""
    n = batch.shape[0]
    padded = torch.nn.functional.pad(batch, (4, 4, 4, 4))
    dx = torch.randint(0, 9, (n,), generator=generator).tolist()
    dy = torch.randint(0, 9, (n,), generator=generator).tolist()
    out = torch.stack([padded[i, :, dy[i] : dy[i] + 32, dx[i] : dx[i] + 32] for i in range(n)])
    flip = torch.rand(n, generator=generator) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


def evaluate(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, norm, device) -> float:
    """Top-1 accuracy (%) on the single original view of each image (paper §4.2)."""
    model.eval()
    correct = 0
    with torch.no_grad():
        for start in range(0, len(x), 1000):
            xb = norm(x[start : start + 1000].to(device))
            correct += (model(xb).argmax(1).cpu() == y[start : start + 1000]).sum().item()
    return 100.0 * correct / len(x)


def train_one(row: str, seed: int, data: dict, args: argparse.Namespace) -> dict:
    device = torch.device(args.device)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)  # shuffling and augmentation
    rng = np.random.default_rng(seed)  # mixup

    x_train, y_train = data["x_train"], data["y_train"]
    n = len(x_train)
    mean = x_train.float().mean(dim=(0, 2, 3), keepdim=True).to(device) / 255
    std = x_train.float().std(dim=(0, 2, 3), keepdim=True).to(device) / 255

    def norm(x_uint8: torch.Tensor) -> torch.Tensor:
        return (x_uint8.float() / 255 - mean) / std

    model = resnet20().to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay
    )
    steps_per_epoch = n // args.batch_size  # the last incomplete batch is dropped
    total = steps_per_epoch * args.epochs
    if row == "baseline":
        milestones = [int(0.5 * total), int(0.75 * total)]
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=0.1)
    else:
        warmup = round(args.warmup_epochs * steps_per_epoch)
        scheduler = WarmupCosineLR(optimizer, warmup_steps=warmup, total_steps=total)
    epsilon = args.epsilon if row in ("smoothing", "mixup") else 0.0
    alpha = args.mixup_alpha if row == "mixup" else 0.0

    start = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(n, generator=generator)
        losses = []
        for b in range(steps_per_epoch):
            ids = order[b * args.batch_size : (b + 1) * args.batch_size]
            xb = norm(augment(x_train[ids], generator).to(device))
            yb = y_train[ids].to(device)
            if alpha > 0:
                lam, index = sample_mixup(len(ids), alpha, rng)
                xb, y_a, y_b = mix(xb, yb, lam, index.to(device))
                loss = mixup_loss(model(xb), y_a, y_b, lam, epsilon)
            else:
                loss = label_smoothing_cross_entropy(model(xb), yb, epsilon)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()  # one step per batch
            losses.append(loss.item())
        if not math.isfinite(losses[-1]):
            raise SystemExit(f"{row} seed {seed}: the loss is {losses[-1]} at epoch {epoch + 1}")
        if (epoch + 1) % args.print_every == 0 or epoch + 1 == args.epochs:
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"  {row:9s} seed {seed} epoch {epoch + 1:3d}/{args.epochs}  "
                f"loss {statistics.fmean(losses):.3f}  next lr {lr:.4f}  "
                f"{time.perf_counter() - start:6.0f} s",
                flush=True,
            )
    accuracy = evaluate(model, data["x_test"], data["y_test"], norm, device)
    return {
        "row": row,
        "seed": seed,
        **settings_of(args),
        "test_acc": round(accuracy, 2),
        "train_loss_last_epoch": round(statistics.fmean(losses), 4),
        "seconds": round(time.perf_counter() - start, 1),  # training + test evaluation
        "device": str(device),
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "machine": platform.processor() or platform.machine(),
    }


def load_runs(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def report(runs: list[dict], settings: dict, path: Path) -> None:
    """Print the ablation table of the runs (read from ``path``) that share ``settings``."""
    chosen = [r for r in runs if all(r.get(k) == v for k, v in settings.items())]
    if not chosen:
        print(f"no run with the settings {settings} in {path}")
        return
    print(f"\nSettings: {settings}; test set: 10,000 images")
    print(
        f"{'row':10s} {'seeds':>5s} {'test top-1 (%) per seed':28s} {'mean':>6s} "
        f"{'std':>5s} {'gain':>6s}   paper gain (ImageNet)"
    )
    previous = None
    for row in ROWS:
        accs = [r["test_acc"] for r in sorted(chosen, key=lambda r: r["seed"]) if r["row"] == row]
        if not accs:
            continue
        mean = statistics.fmean(accs)
        std = statistics.stdev(accs) if len(accs) > 1 else float("nan")
        gain = "" if previous is None else f"{mean - previous:+.2f}"
        i = ROWS.index(row)
        paper = "" if i == 0 else f"{PAPER_TOP1[row] - PAPER_TOP1[ROWS[i - 1]]:+.2f}"
        per_seed = " ".join(f"{a:.2f}" for a in accs)
        print(
            f"{row:10s} {len(accs):5d} {per_seed:28s} {mean:6.2f} {std:5.2f} {gain:>6s}   {paper}"
        )
        previous = mean
    seconds = statistics.fmean(r["seconds"] for r in chosen)
    print(
        f"mean time per run (training + test): {seconds:.0f} s on {chosen[0]['device']}, "
        f"{chosen[0]['threads']} threads"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", nargs="+", choices=ROWS, default=list(ROWS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--per-class", type=int, default=1000, help="training images per class")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=float, default=1.0)
    parser.add_argument("--epsilon", type=float, default=0.1, help="label smoothing")
    parser.add_argument("--mixup-alpha", type=float, default=0.2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data", default="data", help="folder of cifar10.py's cache")
    parser.add_argument("--out", default="results/runs.jsonl")
    parser.add_argument("--print-every", type=int, default=5, help="epochs between two lines")
    parser.add_argument("--report", action="store_true", help="only print the table")
    args = parser.parse_args()

    out = Path(args.out)
    settings = settings_of(args)
    if args.report:
        report(load_runs(out), settings, out)
        return
    if not 0 <= args.warmup_epochs < args.epochs:
        parser.error(f"--warmup-epochs must be >= 0 and < --epochs, got {args.warmup_epochs}")
    if args.per_class * 10 < args.batch_size:
        parser.error(
            f"--per-class {args.per_class} gives {args.per_class * 10} images, fewer than one "
            f"batch of {args.batch_size}: use --per-class {-(-args.batch_size // 10)} or more"
        )

    arrays = load_cifar10(args.data)
    subset = stratified_subset(arrays["y_train"], args.per_class, seed=0)  # the same for all
    data = {
        "x_train": torch.from_numpy(arrays["x_train"][subset]).permute(0, 3, 1, 2).contiguous(),
        "y_train": torch.from_numpy(arrays["y_train"][subset]),
        "x_test": torch.from_numpy(arrays["x_test"]).permute(0, 3, 1, 2).contiguous(),
        "y_test": torch.from_numpy(arrays["y_test"]),
    }
    print(
        f"training on {len(subset):,} images, testing on {len(data['y_test']):,}; "
        f"{torch.get_num_threads()} threads, device {args.device}",
        flush=True,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for row in args.rows:
            done = [r for r in load_runs(out) if r["row"] == row and r["seed"] == seed
                    and all(r.get(k) == v for k, v in settings.items())]  # fmt: skip
            if done:
                print(f"{row} seed {seed}: already in {out} ({done[0]['test_acc']} %)")
                continue
            result = train_one(row, seed, data, args)
            print(
                f"{row} seed {seed}: test top-1 {result['test_acc']:.2f} %, "
                f"{result['seconds']:.0f} s",
                flush=True,
            )
            with open(out, "a") as handle:
                handle.write(json.dumps(result) + "\n")
    report(load_runs(out), settings, out)


if __name__ == "__main__":
    main()
