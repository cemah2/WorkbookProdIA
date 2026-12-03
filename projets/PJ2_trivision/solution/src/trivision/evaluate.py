"""Evaluate the best weights of a run on the validation set, or ONCE on the test set.

    python -m trivision.evaluate runs/<name>                 # validation (as often as you like)
    python -m trivision.evaluate runs/<name> --split test    # the final model only, once

Writes runs/<name>/eval_<split>/: metrics.json, report.md (tables for the README), confusion.png
and errors.png (misclassified images). The test set is evaluated once per run: a second time
needs --force, and the README must then say so (P05 §6).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from trivision.checkpoint import load_checkpoint  # noqa: E402
from trivision.config import load_config  # noqa: E402
from trivision.data import CLASSES, CachedImages, cache_path  # noqa: E402
from trivision.loop import evaluate  # noqa: E402
from trivision.models import build_model, normalization  # noqa: E402
from trivision.report import confusion_matrix, per_class_metrics, wilson_interval  # noqa: E402


def load_best(run_dir: Path) -> tuple[torch.nn.Module, dict]:
    """The model of runs/<name>/best.pt (its architecture comes from the saved configuration)."""
    state = load_checkpoint(run_dir / "best.pt")
    name = state["config"]["model"]["name"]
    model = build_model("resnet18" if name.startswith("resnet18") else name, len(CLASSES))
    model.load_state_dict(state["model"])
    return model.eval(), state


def write_figures(out: Path, confusion: torch.Tensor, images: torch.Tensor, result: dict) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(confusion, cmap="Blues")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            dark = confusion[i, j] > confusion.max() / 2
            ax.text(j, i, int(confusion[i, j]), ha="center", va="center",
                    color="white" if dark else "black")  # fmt: skip
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    fig.tight_layout()
    fig.savefig(out / "confusion.png", dpi=120)
    plt.close(fig)

    wrong = []  # up to 4 errors of each true class: every class gets a look
    for k in range(len(CLASSES)):
        mask = (result["targets"] == k) & (result["predictions"] != k)
        wrong += mask.nonzero().flatten()[:4].tolist()
    if wrong:
        cols = 6
        rows = (len(wrong) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 1.8 * rows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, i in zip(axes.flat, wrong, strict=False):
            ax.imshow(images[i].permute(1, 2, 0).numpy())
            true, pred = CLASSES[result["targets"][i]], CLASSES[result["predictions"][i]]
            ax.set_title(f"{true} -> {pred}", fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "errors.png", dpi=100)
        plt.close(fig)


def markdown(split: str, n: int, correct: int, interval: tuple, rows: list[dict]) -> str:
    lines = [
        f"Accuracy on {split}: {correct}/{n} = {correct / n:.3f} "
        f"(Wilson 95 %: {interval[0]:.3f} to {interval[1]:.3f})",
        "",
        "| class | precision | recall [Wilson 95 %] | F1 | support |",
        "|---|---|---|---|---|",
    ]
    for name, row in zip(CLASSES, rows, strict=True):
        low, high = row["recall_interval"]
        lines.append(f"| {name} | {row['precision']:.3f} | {row['recall']:.3f} "
                     f"[{low:.2f}, {high:.2f}] | {row['f1']:.3f} | {row['support']} |")  # fmt: skip
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--root", help="data folder, if not the one of the run's configuration")
    parser.add_argument("--force", action="store_true", help="evaluate the test set again")
    args = parser.parse_args(argv)
    out = args.run_dir / f"eval_{args.split}"
    if args.split == "test" and out.exists() and not args.force:
        sys.exit(f"{out} exists: the test set of this run was already evaluated. Choose models on "
                 "the validation set; --force only to redo the same evaluation (say so in the "
                 "README).")  # fmt: skip
    cfg = load_config(args.run_dir / "config.yaml")
    model, state = load_best(args.run_dir)
    cache = cache_path(args.root or cfg.data.root, cfg.data.size)
    dataset = CachedImages(cache, args.split)
    mean, std = normalization(cfg.model.name)
    result = evaluate(model, DataLoader(dataset, batch_size=128), device=torch.device("cpu"),
                      mean=mean, std=std)  # fmt: skip
    confusion = confusion_matrix(result["targets"], result["predictions"], len(CLASSES))
    rows = per_class_metrics(confusion)
    for k, row in enumerate(rows):
        row["recall_interval"] = wilson_interval(int(confusion[k, k]), max(1, row["support"]))
    n, correct = len(dataset), int(confusion.diagonal().sum())
    interval = wilson_interval(correct, n)
    out.mkdir(exist_ok=True)
    metrics = {
        "split": args.split, "best_epoch": state["epoch"], "images": n,
        "accuracy": correct / n, "accuracy_wilson95": interval, "loss": result["loss"],
        "per_class": dict(zip(CLASSES, rows, strict=True)), "confusion": confusion.tolist(),
        "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }  # fmt: skip
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    report = markdown(args.split, n, correct, interval, rows)
    (out / "report.md").write_text(report)
    write_figures(out, confusion, dataset.images, result)
    print(report + f"files: {out}/ (metrics.json, report.md, confusion.png, errors.png)")
    return metrics


if __name__ == "__main__":
    main()
