"""Compare finished runs: one Markdown table for the README, from their summary.json.

Usage, from the root of the repository:

    python -m trivision.compare runs/*
    python -m trivision.compare runs/a runs/b --plot curves.png   # + the learning curves
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from trivision.report import wilson_interval  # noqa: E402

VAL_IMAGES = 378  # the validation part of the fixed split


def table(run_dirs: list[Path]) -> str:
    lines = [
        "| run | model | size | device | ranks | global batch | epochs | best val accuracy "
        "[Wilson 95 %] | images/s | training time |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for run_dir in run_dirs:
        if not (run_dir / "summary.json").exists():
            continue  # unfinished or interrupted run
        s = json.loads((run_dir / "summary.json").read_text())
        device = json.loads((run_dir / "run.json").read_text())["device"]
        correct = round(s["best_val_accuracy"] * VAL_IMAGES)
        low, high = wilson_interval(correct, VAL_IMAGES)
        lines.append(
            f"| {s['run']} | {s['model']} | {s['size']} | {device} | {s['world_size']} | "
            f"{s['global_batch']} | {s['epochs']} | {s['best_val_accuracy']:.3f} "
            f"[{low:.2f}, {high:.2f}] | {s['images_per_second']} | {s['train_seconds']:.0f} s |"
        )
    return "\n".join(lines)


def plot(run_dirs: list[Path], out: Path) -> None:
    """Validation accuracy and training loss per epoch, one line per run (history.csv)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    for run_dir in run_dirs:
        if not (run_dir / "history.csv").exists():
            continue
        with open(run_dir / "history.csv", newline="") as handle:
            rows = list(csv.DictReader(handle))
        epochs = [int(r["epoch"]) for r in rows]
        left.plot(epochs, [float(r["val_accuracy"]) for r in rows], marker="o", label=run_dir.name)
        right.plot(epochs, [float(r["train_loss"]) for r in rows], marker="o", label=run_dir.name)
    left.set(xlabel="epoch", ylabel="validation accuracy", title="Validation accuracy")
    right.set(xlabel="epoch", ylabel="training loss", title="Training loss (label smoothing)")
    for ax in (left, right):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--plot", type=Path, help="also draw the curves into this PNG file")
    args = parser.parse_args(argv)
    print(table(args.run_dirs))
    if args.plot:
        plot(args.run_dirs, args.plot)
        print(f"curves: {args.plot}")


if __name__ == "__main__":
    main()
