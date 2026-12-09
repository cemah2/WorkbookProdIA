"""P17 lab · The validation loss of one or several runs, against the tokens seen (provided).

    python plot_runs.py runs/nano --out nano.png
    python plot_runs.py runs/nano runs/k --out compare.png

Reads ``<run>/log.csv`` (written by ``train.py``) and draws the validation loss and the training
loss (moving average) against the number of training tokens, with ln(vocabulary) as a dashed
line: the loss of a model that knows nothing.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fig, ax = plt.subplots(figsize=(7, 4))
    vocab = None
    for run in args.runs:
        with open(run / "log.csv") as handle:
            rows = list(csv.DictReader(handle))
        vocab = json.loads((run / "config.json").read_text())["vocab_size"]
        tokens = [int(r["tokens"]) / 1e6 for r in rows]
        ax.plot(
            tokens,
            [float(r["val_loss"]) for r in rows],
            "o-",
            markersize=3,
            label=f"{run.name}: validation",
        )
        train = [
            (t, float(r["train_loss"]))
            for t, r in zip(tokens, rows, strict=True)
            if r["train_loss"] != "nan"
        ]
        ax.plot(
            *zip(*train, strict=True),
            "--",
            alpha=0.7,
            label=f"{run.name}: training (moving average)",
        )
        last = rows[-1]
        print(
            f"{run.name}: {int(last['tokens']):,} tokens, val loss {float(last['val_loss']):.3f}, "
            f"perplexity {float(last['val_ppl']):.2f}"
        )
    ax.axhline(math.log(vocab), color="gray", linestyle=":", label=f"ln {vocab} (a uniform guess)")
    ax.set_xlabel("training tokens (millions)")
    ax.set_ylabel("loss (nats per token)")
    ax.set_ylim(top=math.log(vocab) + 0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=100)
    print(f"figure: {args.out}")


if __name__ == "__main__":
    main()
