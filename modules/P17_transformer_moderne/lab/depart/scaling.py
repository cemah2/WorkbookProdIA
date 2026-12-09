"""P17 lab · A mini scaling law: four NanoLLM sizes, the same tokens (P17.15, provided).

    python scaling.py                        # 4 sizes x 2 M tokens; resumes where it stopped
    python scaling.py --tokens 1e6           # quicker
    python scaling.py --plot                 # the figure, from the finished runs

The four sizes go from 95 thousand to 4.2 million parameters (without the embeddings, as in
Kaplan et al. 2020), each trained by ``train.py`` on the same number of tokens, with the same
recipe. After the three smallest, the script fits a straight line to log(loss) against
log(parameters), L = a · N^(-α), and prints the loss it predicts for the largest BEFORE training
it (write it down: that is the 🔮). At the end: the four measured losses, α, the gap between the
prediction and the measure, and ``<out>/scaling.json``. ``--plot`` draws ``<out>/scaling.png``:
the final loss against N (log-log), and every validation point against the compute 6·N·D.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from train import parser as train_parser
from train import train

SIZES = {  # name: (dim, layers, heads, kv_heads)
    "S1": (64, 2, 4, 1),
    "S2": (128, 3, 4, 1),
    "S3": (192, 4, 6, 2),
    "S4": (256, 6, 8, 2),
}


def fit_power_law(params: list[float], losses: list[float]) -> tuple[float, float]:
    """Least squares on log L = log a - α log N; returns (a, α)."""
    slope, intercept = np.polyfit(np.log(params), np.log(losses), 1)
    return math.exp(intercept), -slope


def run_size(name: str, args: argparse.Namespace) -> dict:
    folder = args.out / name
    if (folder / "result.json").exists():
        return json.loads((folder / "result.json").read_text())
    dim, layers, heads, kv_heads = SIZES[name]
    train_args = train_parser().parse_args(
        [
            "--out", str(folder), "--data", str(args.data),
            "--dim", str(dim), "--layers", str(layers), "--heads", str(heads),
            "--kv-heads", str(kv_heads), "--tokens", str(args.tokens),
            "--eval-every", "50", "--eval-tokens", "65536", "--threads", str(args.threads),
        ]
    )  # fmt: skip
    result = train(train_args)
    (folder / "result.json").write_text(json.dumps(result) + "\n")
    return result


def plot(out: Path) -> None:
    import matplotlib  # noqa: PLC0415 (only the figure needs it)

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.ticker import NullFormatter, ScalarFormatter  # noqa: PLC0415

    summary = json.loads((out / "scaling.json").read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    n = [summary["runs"][s]["params"] for s in SIZES]
    loss = [summary["runs"][s]["val_loss"] for s in SIZES]
    a, alpha = summary["fit3"]["a"], summary["fit3"]["alpha"]
    grid = np.geomspace(min(n) / 1.5, max(n) * 1.5, 50)
    left.loglog(n, loss, "o", color="tab:blue", label="measured (final validation loss)")
    left.loglog(
        grid, a * grid ** (-alpha), "--", color="tab:gray", label=f"fit on S1-S3: α = {alpha:.3f}"
    )
    left.loglog(
        [n[-1]],
        [summary["prediction_S4"]],
        "x",
        color="tab:red",
        markersize=10,
        label="prediction for S4",
    )
    for s, x, y in zip(SIZES, n, loss, strict=True):
        left.annotate(s, (x, y), textcoords="offset points", xytext=(5, 5))
    left.set_xlabel("parameters N (without embeddings)")
    left.set_ylabel("validation loss (nats / token)")
    left.set_title(f"Loss against size, {summary['tokens'] / 1e6:.1f} M tokens each")
    left.legend(fontsize=8)
    for s in SIZES:
        with open(out / s / "log.csv") as handle:
            rows = [r for r in csv.DictReader(handle) if int(r["tokens"]) > 0]
        compute = [6 * summary["runs"][s]["params"] * int(r["tokens"]) for r in rows]
        right.loglog(compute, [float(r["val_loss"]) for r in rows], ".-", label=s)
    right.set_xlabel("compute C = 6 N D (FLOPs)")
    right.set_ylabel("validation loss (nats / token)")
    right.set_title("Every validation point against compute")
    right.legend(fontsize=8)
    for ax in (left, right):  # plain numbers on the log-scale loss axis
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
    left.set_yticks([2.6, 2.8, 3.0, 3.2, 3.4, 3.6])
    right.set_yticks([3, 4, 5, 6])
    fig.tight_layout()
    fig.savefig(out / "scaling.png", dpi=100)
    print(f"figure: {out / 'scaling.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("runs/scaling"))
    parser.add_argument("--data", type=Path, default=Path("/data/tinystories"))
    parser.add_argument("--tokens", type=float, default=2e6)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.plot:
        plot(args.out)
        return
    runs = {}
    for name in ("S1", "S2", "S3"):
        runs[name] = run_size(name, args)
    small = [runs[s] for s in ("S1", "S2", "S3")]
    a, alpha = fit_power_law([r["params"] for r in small], [r["val_loss"] for r in small])
    dim, layers, heads, kv = SIZES["S4"]
    from nanollm import Config, NanoLLM  # noqa: PLC0415

    n4 = NanoLLM(Config(dim=dim, n_layers=layers, n_heads=heads, n_kv_heads=kv)).num_params()
    prediction = a * n4 ** (-alpha)
    print(
        f"\nfit on S1, S2, S3: L = {a:.3f} * N^(-{alpha:.4f}); S4 has {n4:,} parameters: "
        f"predicted loss {prediction:.3f}. Write it down, then wait for S4.\n"
    )
    runs["S4"] = run_size("S4", args)
    print(
        f"\n{'size':>4} {'N (no emb.)':>12} {'tokens':>10} {'val loss':>9} {'ppl':>7} "
        f"{'seconds':>8}"
    )
    for name, r in runs.items():
        print(
            f"{name:>4} {r['params']:12,} {r['tokens']:10,} {r['val_loss']:9.4f} "
            f"{r['val_ppl']:7.2f} {r['seconds']:8.0f}"
        )
    measured = runs["S4"]["val_loss"]
    a4, alpha4 = fit_power_law(
        [r["params"] for r in runs.values()], [r["val_loss"] for r in runs.values()]
    )
    print(
        f"S4: predicted {prediction:.3f}, measured {measured:.3f} (gap "
        f"{measured - prediction:+.3f}); "
        f"fit on the four sizes: α = {alpha4:.4f}"
    )
    summary = {
        "tokens": runs["S4"]["tokens"],
        "runs": runs,
        "fit3": {"a": a, "alpha": alpha},
        "fit4": {"a": a4, "alpha": alpha4},
        "prediction_S4": prediction,
    }
    (args.out / "scaling.json").write_text(json.dumps(summary, indent=2) + "\n")
    plot(args.out)


if __name__ == "__main__":
    main()
