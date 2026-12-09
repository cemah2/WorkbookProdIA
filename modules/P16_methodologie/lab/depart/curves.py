"""P16 lab · Draw the loss and the gradient norm of some runs, with their spikes (provided).

    python curves.py curves/warmup/*_seed0.csv --out curves_warmup.png

Each CSV comes from ``train.py --curve`` or from a protocol with ``"curves": true``. The spikes
are those found by YOUR ``find_spikes`` (P16.7), window 50, factor 3; they are also printed.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "katas"))  # your katas

from stability import find_spikes  # noqa: E402  (P16.7)


def read_curve(path: Path) -> dict[str, list[float]]:
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {key: [float(r[key]) for r in rows] for key in ("step", "lr", "loss", "grad_norm")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", nargs="+")
    parser.add_argument("--out", default="curves.png")
    args = parser.parse_args()

    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for name in args.csv:
        curve = read_curve(Path(name))
        label = Path(name).stem
        loss_spikes = find_spikes(curve["loss"], window=50, factor=3.0)
        norm_spikes = find_spikes(curve["grad_norm"], window=50, factor=3.0)
        finite = [v for v in curve["grad_norm"] if math.isfinite(v)]
        print(
            f"{label}: {len(curve['step'])} steps, last loss {curve['loss'][-1]:.3f}, "
            f"max grad norm {max(finite):.1f}, loss spikes at {loss_spikes[:8]}, "
            f"grad-norm spikes at {norm_spikes[:8]}"
        )
        (line,) = axes[0].plot(curve["step"], curve["loss"], label=label, linewidth=1)
        axes[0].scatter(
            [curve["step"][i] for i in loss_spikes],
            [curve["loss"][i] for i in loss_spikes],
            color=line.get_color(),
            marker="x",
        )
        axes[1].plot(curve["step"], curve["grad_norm"], color=line.get_color(), linewidth=1)
        axes[1].scatter(
            [curve["step"][i] for i in norm_spikes],
            [curve["grad_norm"][i] for i in norm_spikes],
            color=line.get_color(),
            marker="x",
        )
        axes[2].plot(curve["step"], curve["lr"], color=line.get_color(), linewidth=1)
    axes[0].set_title("crosses: the spikes found by find_spikes (P16.7)", fontsize=9)
    axes[0].set_ylabel("training loss")
    axes[0].set_yscale("log")
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel("gradient norm (before clipping)")
    axes[1].set_yscale("log")
    axes[2].set_ylabel("learning rate")
    axes[2].set_xlabel("step (one batch)")
    fig.tight_layout()
    fig.savefig(args.out, dpi=100)
    print(f"figure: {args.out}")


if __name__ == "__main__":
    main()
