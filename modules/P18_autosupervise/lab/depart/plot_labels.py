"""P18 lab · Validation accuracy against the number of labels (provided).

    python plot_labels.py               # reads runs/results.jsonl, writes figures/labels.png
    python plot_labels.py --zero-shot 0.62 --zero-shot-name "zero-shot SigLIP 2"   # a dashed line

One line per representation (frozen + linear probe) or per training method (supervised from
scratch, fine-tuning), one point per fraction of labels; if a result was measured twice, the
last one counts. The x axis is logarithmic: 10 % to 100 % is the same width as 1 % to 10 %.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# fixed order of the colors (a color follows a method, never its rank)
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
MARKERS = ("o", "s", "^", "D", "v", "P", "X")


def load(path: Path) -> dict[str, dict[int, float]]:
    """{series name: {number of labeled images: validation accuracy}}."""
    series: dict[str, dict[int, float]] = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if "probe_val" in row:
            name, acc = f"{row['representation']} (linear probe)", row["probe_val"]
        else:
            name, acc = row["representation"], row["finetune_val"]
        series.setdefault(name, {})[row["labeled"]] = acc
    return series


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", type=Path, default=Path("runs/results.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("figures/labels.png"))
    parser.add_argument("--zero-shot", type=float, help="a zero-shot accuracy (0 labels)")
    parser.add_argument("--zero-shot-name", default="zero-shot", help="its label on the figure")
    parser.add_argument("--only", nargs="+", help="the series to draw, in this order")
    args = parser.parse_args()

    if not args.results.exists():
        raise SystemExit(f"{args.results} not found: run evaluate.py or supervised.py first")
    series = load(args.results)
    names = args.only or list(series)
    missing = [name for name in names if name not in series]
    if missing:
        raise SystemExit(
            f"no result named {missing} in {args.results}; available: {sorted(series)}"
        )
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.set_xscale("log")
    ends = []
    for i, name in enumerate(names):
        points = sorted(series[name].items())
        xs, ys = [p[0] for p in points], [100 * p[1] for p in points]
        ax.plot(
            xs,
            ys,
            color=COLORS[i % len(COLORS)],
            marker=MARKERS[i % len(MARKERS)],
            linewidth=2,
            markersize=7,
            label=name,
        )
        ends.append([ys[-1], ys[-1], xs[-1]])  # [value, label position, x]
    ends.sort()
    for j in range(1, len(ends)):  # push labels apart: at least 2.5 points between two labels
        ends[j][1] = max(ends[j][1], ends[j - 1][1] + 2.5)
    for value, position, x in ends:
        ax.annotate(
            f"{value:.0f} %",
            (x, value),
            xytext=(x * 1.08, position),
            va="center",
            fontsize=8,
            color="#191919",
        )
    all_x = sorted({x for name in names for x in series[name]})
    ax.set_xticks(all_x, [str(x) for x in all_x])
    ax.minorticks_off()
    ax.set_xlim(all_x[0] / 1.25, all_x[-1] * 1.35)
    if args.zero_shot is not None:
        ax.axhline(100 * args.zero_shot, color="#666666", linestyle="--", linewidth=1.5)
        ax.annotate(
            f"{args.zero_shot_name} (0 labels): {100 * args.zero_shot:.0f} %",
            (all_x[0] / 1.2, 100 * args.zero_shot),
            xytext=(0, 4),
            textcoords="offset points",
            fontsize=8,
            color="#666666",
        )
    ax.set_xlabel("labeled training images (log scale)")
    ax.set_ylabel("validation accuracy (%)")
    ax.set_title("TriVision: validation accuracy by number of labels", fontsize=11)
    ax.grid(True, color="#e5e5e5", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.text(
        0.01,
        -0.2,
        "one seed and one subset per point; 378 validation images: ± 3 to 5 points (95 %)",
        transform=ax.transAxes,
        fontsize=7.5,
        color="#666666",
    )
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
