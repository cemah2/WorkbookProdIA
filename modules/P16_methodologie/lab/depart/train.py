"""P16 lab · One training run of TriNet, fully described by its configuration (provided).

    python train.py                                   # the base recipe, seed 0
    python train.py --warmup-epochs 0 --seed 3        # change one thing
    python train.py --norm none --lr 0.01 --clip 0 --curve curves/demo.csv

It uses YOUR katas: ``clip_grad_norm`` and ``find_spikes`` (P16.7) at every step, and ``Lion``
(P16.9) when ``--optimizer lion``. A run never looks at the test images unless ``--test``.

The base recipe (``RunConfig`` defaults): AdamW, peak learning rate 3e-3, weight decay 0.05,
linear warmup over 2 epochs then cosine down to 0 (one scheduler step per batch), gradient
clipping at norm 1.0, batch norm, batches of 64, random horizontal flips, 20 epochs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "katas"))  # your katas
sys.path.insert(0, str(HERE))

from models import trinet  # noqa: E402
from trivision_data import DEFAULT_CACHE, batches, load, normalize  # noqa: E402


@dataclass
class RunConfig:
    optimizer: str = "adamw"  # adamw | lion | sgd
    lr: float = 3e-3  # peak learning rate
    weight_decay: float = 0.05
    warmup_epochs: float = 2.0  # 0: no warmup
    epochs: int = 20
    batch_size: int = 64
    clip: float = 1.0  # max global gradient norm; 0: no clipping (the norm is still measured)
    norm: str = "bn"  # bn | ln | none (models.py)
    augment: bool = True
    seed: int = 0


def build_optimizer(cfg: RunConfig, params) -> torch.optim.Optimizer:
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=0.9, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "lion":
        from lion import Lion  # noqa: PLC0415 (your kata P16.9, imported only when used)

        return Lion(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    raise ValueError(f"unknown optimizer {cfg.optimizer!r}")


def lr_factor(step: int, warmup_steps: int, total_steps: int) -> float:
    """Linear warmup ((step + 1) / warmup_steps), then a cosine from 1 to 0 (P15 §4)."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


@torch.inference_mode()
def evaluate(model, images, labels) -> tuple[float, float]:
    """(accuracy in %, mean cross-entropy) on a whole split, in eval mode."""
    model.eval()
    logits = model(normalize(images))
    model.train()
    accuracy = (logits.argmax(1) == labels).float().mean().item() * 100
    return accuracy, F.cross_entropy(logits, labels).item()


def train(
    cfg: RunConfig,
    cache: str | Path = DEFAULT_CACHE,
    curve: str | Path | None = None,
    test: bool = False,
) -> dict:
    """Train one model with ``cfg``; return the configuration and the measurements."""
    from stability import clip_grad_norm, find_spikes  # noqa: PLC0415 (your kata P16.7)

    data = load(cache)
    x_train, y_train = data["train"]
    torch.manual_seed(cfg.seed)  # the initial weights
    generator = torch.Generator().manual_seed(cfg.seed)  # the order of the batches, the flips
    model = trinet(cfg.norm)
    optimizer = build_optimizer(cfg, model.parameters())
    steps_per_epoch = len(x_train) // cfg.batch_size
    total = steps_per_epoch * cfg.epochs
    warmup = round(cfg.warmup_epochs * steps_per_epoch)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, warmup, total))
    max_norm = cfg.clip if cfg.clip > 0 else float("inf")  # inf: measure, do not clip

    rows, losses, grad_norms = [], [], []
    diverged_at = None
    started = time.perf_counter()
    step = 0
    for epoch in range(cfg.epochs):
        for x, y in batches(x_train, y_train, cfg.batch_size, generator, cfg.augment):
            loss = F.cross_entropy(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = clip_grad_norm(model.parameters(), max_norm).item()  # before clipping
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
            grad_norms.append(norm)
            rows.append((step, epoch, lr, loss.item(), norm))
            step += 1
            if not math.isfinite(loss.item()):
                diverged_at = step
                break
        if diverged_at is not None:
            break

    if diverged_at is None:
        val_acc, val_loss = evaluate(model, *data["val"])
    else:
        val_acc, val_loss = float("nan"), float("nan")
    result = {
        **asdict(cfg),
        "val_acc": round(val_acc, 2),
        "val_loss": round(val_loss, 4),
        "train_loss_last_epoch": round(sum(losses[-steps_per_epoch:]) / steps_per_epoch, 4),
        "max_grad_norm": round(max(grad_norms), 2),
        "loss_spikes": len(find_spikes(losses, window=50, factor=3.0)),
        "grad_norm_spikes": len(find_spikes(grad_norms, window=50, factor=3.0)),
        "diverged_at_step": diverged_at,
        "steps": step,
        "seconds": round(time.perf_counter() - started, 1),
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
    }
    if test and diverged_at is None:
        result["test_acc"] = round(evaluate(model, *data["test"])[0], 2)
    if curve is not None:
        path = Path(curve)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["step", "epoch", "lr", "loss", "grad_norm"])
            writer.writerows(rows)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for f in fields(RunConfig):
        flag = "--" + f.name.replace("_", "-")
        if f.type in ("bool", bool):
            parser.add_argument(
                flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=f.default
            )
        else:
            kind = (
                {"str": str, "float": float, "int": int}[f.type]
                if isinstance(f.type, str)
                else f.type
            )
            parser.add_argument(flag, type=kind, default=f.default)
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--curve", default=None, help="CSV of the loss and gradient norm per step")
    parser.add_argument("--test", action="store_true", help="also measure the test accuracy")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = RunConfig(**{f.name: getattr(args, f.name) for f in fields(RunConfig)})
    print(json.dumps(train(cfg, args.cache, args.curve, args.test), indent=2))


if __name__ == "__main__":
    main()
