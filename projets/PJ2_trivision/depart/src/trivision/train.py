"""Train a TriVision model: one process, or several with torchrun (DDP). Resumable.

    python -m trivision.train                                   # conf/train.yaml as is
    python -m trivision.train model.name=trinet train.epochs=15 run.name=trinet-15
    python -m trivision.train --resume runs/trinet-15           # after an interruption
    torchrun --standalone --nproc-per-node 2 -m trivision.train train.threads=6

Every run writes runs/<name>/: config.yaml (the resolved configuration), run.json (code, data
and environment), history.csv (one line per epoch), last.pt (to resume), best.pt (the weights
of the best validation accuracy), summary.json. MLflow comes after: trivision.tracking.
"""

import argparse
import csv
import json
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

import torch
import torchvision
import yaml
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from trivision import distributed
from trivision.checkpoint import load_checkpoint, save_checkpoint
from trivision.config import Config, load_config
from trivision.data import CLASSES, SPLIT, CachedImages, cache_path, sha256_of
from trivision.loop import evaluate, train_one_epoch
from trivision.models import (
    build_model,
    download_weights,
    normalization,
    param_groups,
    set_backbone_trainable,
)
from trivision.schedule import make_scheduler, scaled_learning_rate

HISTORY_FIELDS = [
    "epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "lr",
    "images_per_second", "data_share", "seconds", "backbone_frozen",
]  # fmt: skip


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("overrides", nargs="*", help="section.key=value, e.g. train.epochs=3")
    parser.add_argument("--config", type=Path, default=Path("conf/train.yaml"))
    parser.add_argument("--resume", type=Path, help="run folder to resume (its last.pt)")
    parser.add_argument("--stop-after", type=int, help="stop after N epochs: simulate a crash")
    return parser.parse_intermixed_args(argv)  # options and overrides in any order


def git_state() -> dict[str, str]:
    """The commit of the code and whether the working tree differs from it (P05 §3)."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()  # fmt: skip
        status = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True,
                                check=True).stdout  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "unknown", "git_dirty": "unknown"}
    return {"git_commit": commit, "git_dirty": str(bool(status.strip())).lower()}


def run_metadata(cfg: Config, d: distributed.Dist, cache: Path) -> dict[str, str]:
    """What a reader needs to trust and redo this run: code, data, environment (tags in MLflow)."""
    if d.device.type == "cuda":
        device = torch.cuda.get_device_name(d.device)
    else:  # the processor's name, e.g. "Intel(R) Xeon(R) E-2378G CPU @ 2.80GHz"
        cpuinfo = Path("/proc/cpuinfo")
        lines = cpuinfo.read_text().splitlines() if cpuinfo.exists() else []
        names = [line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")]
        device = names[0] if names else platform.machine()
    return {
        **git_state(),
        "cache_sha256": sha256_of(cache),
        "split_sha256": sha256_of(SPLIT),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "device": f"{d.device.type}: {device}",
        "world_size": str(d.world_size),
        "threads_per_rank": str(torch.get_num_threads()),
        "host": socket.gethostname(),
        "platform": "kaggle" if "KAGGLE_KERNEL_RUN_TYPE" in os.environ else "local",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def write_history(path: Path, history: list[dict]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(history)


def make_loaders(cfg: Config, d: distributed.Dist) -> tuple[DataLoader, DataLoader, Path]:
    cache = cache_path(cfg.data.root, cfg.data.size)
    if not cache.exists():
        sys.exit(f"{cache} not found: python -m trivision.data cache --root {cfg.data.root} "
                 f"--size {cfg.data.size}")  # fmt: skip
    train_set, val_set = CachedImages(cache, "train"), CachedImages(cache, "val")
    # Every rank gets its share of each epoch; set_epoch changes the order (P10 §3).
    sampler = DistributedSampler(train_set, num_replicas=d.world_size, rank=d.rank, shuffle=True,
                                 seed=cfg.seed)  # fmt: skip
    workers = cfg.train.num_workers
    common = {"num_workers": workers, "pin_memory": d.device.type == "cuda",
              "persistent_workers": workers > 0}  # fmt: skip
    train_loader = DataLoader(train_set, batch_size=cfg.train.batch_size, sampler=sampler,
                              drop_last=True, **common)  # fmt: skip
    val_loader = DataLoader(val_set, batch_size=128, shuffle=False, **common)
    return train_loader, val_loader, cache


def build(cfg: Config, d: distributed.Dist, steps_per_epoch: int) -> dict:
    """The model (wrapped by DDP when there are several processes), optimizer, schedule, scaler."""
    pretrained = cfg.model.name == "resnet18_pretrained"
    weights = None
    if pretrained:  # one download, by the main process, before the others read the file
        if d.is_main:
            download_weights(cfg.model.weights_dir)
        distributed.barrier(d)
        weights = download_weights(cfg.model.weights_dir)
    torch.manual_seed(cfg.seed)  # the same new head on every rank (DDP broadcasts it anyway)
    model = build_model(cfg.model.name, len(CLASSES), weights).to(d.device)
    if cfg.train.channels_last:
        model = model.to(memory_format=torch.channels_last)
    global_batch = cfg.train.batch_size * d.world_size
    lr = scaled_learning_rate(cfg.train.lr, cfg.train.base_batch, global_batch, cfg.train.scale_lr)
    # pretrained: a smaller learning rate for the backbone than for the new head
    params = param_groups(model, lr, lr * cfg.train.backbone_lr_factor) if pretrained else None
    optimizer = torch.optim.AdamW(params or model.parameters(), lr=lr,
                                  weight_decay=cfg.train.weight_decay)  # fmt: skip
    total = cfg.train.epochs * steps_per_epoch
    scheduler = make_scheduler(optimizer, total, cfg.train.warmup_epochs * steps_per_epoch)
    amp = cfg.train.amp and d.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if amp else None
    wrapped: nn.Module = model
    if d.backend is not None:
        # DDP only synchronizes the parameters that require a gradient WHEN IT IS BUILT: it must
        # see the whole backbone, even if it is frozen for the first epochs; while it is frozen,
        # its parameters get no gradient, which find_unused_parameters accepts.
        ids = [d.local_rank] if d.device.type == "cuda" else None
        unused = pretrained and cfg.model.freeze_epochs > 0
        wrapped = DistributedDataParallel(model, device_ids=ids, find_unused_parameters=unused)
    return {"model": model, "wrapped": wrapped, "optimizer": optimizer, "scheduler": scheduler,
            "scaler": scaler, "lr": lr, "global_batch": global_batch, "amp": amp}  # fmt: skip


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    if args.resume:
        if args.overrides:
            sys.exit("--resume takes the configuration of the run: no override allowed")
        run_dir = args.resume
        cfg = load_config(run_dir / "config.yaml")
    else:
        cfg = load_config(args.config, args.overrides)
        name = cfg.run.name or f"{cfg.model.name}-{cfg.data.size}-{time.strftime('%Y%m%d-%H%M%S')}"
        run_dir = Path(cfg.run.dir) / name
    d = distributed.setup(cfg.train.threads)
    train_loader, val_loader, cache = make_loaders(cfg, d)
    parts = build(cfg, d, len(train_loader))
    model, wrapped, optimizer = parts["model"], parts["wrapped"], parts["optimizer"]
    scheduler, scaler = parts["scheduler"], parts["scaler"]
    mean, std = normalization(cfg.model.name)
    pretrained = cfg.model.name == "resnet18_pretrained"
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.train.label_smoothing)

    start_epoch, best, history = 0, -1.0, []
    if args.resume:
        state = load_checkpoint(run_dir / "last.pt", map_location=d.device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if scaler is not None and state.get("scaler"):
            scaler.load_state_dict(state["scaler"])
        start_epoch, best, history = state["epoch"] + 1, state["best_accuracy"], state["history"]
    elif d.is_main:
        if run_dir.exists():
            sys.exit(f"{run_dir} already exists: choose another run.name, or --resume it")
        run_dir.mkdir(parents=True)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
        (run_dir / "run.json").write_text(json.dumps(run_metadata(cfg, d, cache), indent=2))
    if d.is_main:
        resumed = f"; resumed at epoch {start_epoch + 1}" if args.resume else ""
        threads = torch.get_num_threads()
        print(f"run {run_dir}: {cfg.model.name} {cfg.data.size}, world {d.world_size} "
              f"({d.device.type}, {threads} thread{'s' * (threads > 1)} per rank), batch "
              f"{cfg.train.batch_size} per rank (global {parts['global_batch']}), lr "
              f"{parts['lr']:.2e} ({cfg.train.scale_lr}), {len(train_loader)} steps per epoch"
              f"{resumed}", flush=True)  # fmt: skip

    done_here = 0
    for epoch in range(start_epoch, cfg.train.epochs):
        frozen = pretrained and epoch < cfg.model.freeze_epochs
        if pretrained:
            set_backbone_trainable(model, not frozen)
        train_loader.sampler.set_epoch(epoch)
        # Everything random derives from (seed, epoch, rank): a resumed run redoes the same.
        generator = None
        if cfg.train.augment:
            generator = torch.Generator().manual_seed(cfg.seed * 100_000 + epoch * 100 + d.rank)
        started = time.perf_counter()
        stats = train_one_epoch(wrapped, train_loader, optimizer, scheduler, device=d.device,
                                mean=mean, std=std, loss_fn=loss_fn, generator=generator,
                                scaler=scaler, amp=parts["amp"],
                                channels_last=cfg.train.channels_last)  # fmt: skip
        seconds = time.perf_counter() - started
        train_loss = distributed.mean_over_ranks(stats["loss"], d)
        train_accuracy = distributed.mean_over_ranks(stats["accuracy"], d)
        if d.is_main:
            val = evaluate(model, val_loader, device=d.device, mean=mean, std=std,
                           channels_last=cfg.train.channels_last)  # fmt: skip
            busy = stats["data_seconds"] + stats["compute_seconds"]
            row = {
                "epoch": epoch + 1,
                "train_loss": round(train_loss, 5),
                "train_accuracy": round(train_accuracy, 5),
                "val_loss": round(val["loss"], 5),
                "val_accuracy": round(val["accuracy"], 5),
                "lr": f"{optimizer.param_groups[-1]['lr']:.3e}",
                "images_per_second": round(stats["images"] * d.world_size / busy, 1),
                "data_share": round(stats["data_seconds"] / busy, 4),
                "seconds": round(seconds, 2),
                "backbone_frozen": frozen,
            }
            history.append(row)
            write_history(run_dir / "history.csv", history)
            if val["accuracy"] > best:
                best = val["accuracy"]
                save_checkpoint({"model": model.state_dict(), "epoch": epoch + 1,
                                 "val_accuracy": best, "classes": list(CLASSES),
                                 "config": cfg.to_dict()}, run_dir / "best.pt")  # fmt: skip
            print(f"epoch {epoch + 1}/{cfg.train.epochs}: train loss {train_loss:.3f} acc "
                  f"{train_accuracy:.3f} | val loss {val['loss']:.3f} acc {val['accuracy']:.3f} "
                  f"| {row['images_per_second']} img/s (data {100 * row['data_share']:.0f} %) "
                  f"| {seconds:.1f} s" + (" | backbone frozen" if frozen else ""),
                  flush=True)  # fmt: skip
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else {},
            "epoch": epoch,
            "best_accuracy": best,
            "history": history,
            "config": cfg.to_dict(),
        }
        save_checkpoint(state, run_dir / "last.pt", is_main=d.is_main,
                        barrier=lambda: distributed.barrier(d))  # fmt: skip
        done_here += 1
        if args.stop_after and done_here >= args.stop_after and epoch + 1 < cfg.train.epochs:
            if d.is_main:
                launcher = (
                    "python"
                    if d.world_size == 1
                    else (f"torchrun --standalone --nproc-per-node {d.world_size}")
                )  # the same launcher
                print(f"stopped after epoch {epoch + 1} (--stop-after): resume with "
                      f"{launcher} -m trivision.train --resume {run_dir}", flush=True)  # fmt: skip
            distributed.cleanup(d)
            return run_dir

    if d.is_main:
        last = history[-1]
        summary = {
            "run": run_dir.name, "model": cfg.model.name, "size": cfg.data.size,
            "epochs": cfg.train.epochs, "world_size": d.world_size,
            "global_batch": parts["global_batch"], "best_val_accuracy": best,
            "best_epoch": max(history, key=lambda r: r["val_accuracy"])["epoch"],
            "final_val_accuracy": last["val_accuracy"],
            "images_per_second": sorted(r["images_per_second"] for r in history)[len(history) // 2],
            "train_seconds": round(sum(r["seconds"] for r in history), 1),
        }  # fmt: skip
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        print(f"best val accuracy {best:.3f} (epoch {summary['best_epoch']}); {run_dir}/best.pt",
              flush=True)  # fmt: skip
    distributed.cleanup(d)
    return run_dir


if __name__ == "__main__":
    main()
