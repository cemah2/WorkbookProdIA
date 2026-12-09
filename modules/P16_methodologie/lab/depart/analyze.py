"""P16 lab · Analyze the runs of a protocol, with YOUR katas P16.3 and P16.4 (provided).

    python analyze.py protocol_ablation.json              # the table and the decisions
    python analyze.py protocol_ablation.json --figure     # + results/<name>.png

For every configuration compared with the baseline, on the protocol's metric (one value per
seed): the mean and standard deviation; the paired differences, seed by seed; two 95 %
intervals of the mean paired difference: the percentile bootstrap (``bootstrap_ci``, P16.3),
too narrow with 5 values, and Student's (SciPy), which assumes roughly normal differences;
three p-values:
the permutation test on the two groups (``permutation_test``, P16.4, exact with 5 + 5 values),
the paired permutation test (exact: 2^5 = 32 sign flips), and Welch's t-test (SciPy, for
comparison); then the Holm correction of the test named in the protocol, and the decision.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "katas"))  # your katas
sys.path.insert(0, str(HERE))

from experiment import load_protocol, load_results, run_config  # noqa: E402
from stats import bootstrap_ci, permutation_test  # noqa: E402  (P16.3, P16.4)


def holm(pvalues: list[float]) -> list[float]:
    """Holm-adjusted p-values (step-down Bonferroni): compare each one with the protocol's alpha.

    Sort the m p-values; the k-th smallest (k = 1 … m) is multiplied by (m - k + 1); each adjusted
    value is then at least the previous one (a running maximum), and at most 1.
    """
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def fmt_p(p: float) -> str:
    """A p-value in 8 characters: 4 decimals, or scientific notation below 0.001."""
    return f"{p:8.4f}" if p >= 1e-3 else f"{p:8.1e}"


def values_by_seed(runs: list[dict], protocol: dict, name: str, metric: str) -> dict[int, float]:
    """{seed: metric} of the runs of configuration ``name`` done with the protocol's settings."""
    out = {}
    for seed in protocol["seeds"]:
        cfg = vars(run_config(protocol, name, seed))
        for r in runs:
            if r["config"] == name and all(r.get(k) == v for k, v in cfg.items()):
                out[seed] = r[metric]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("protocol")
    parser.add_argument("--figure", action="store_true", help="draw results/<name>.png")
    args = parser.parse_args()

    protocol = load_protocol(args.protocol)
    runs = load_results(Path("results") / f"{protocol['name']}.jsonl")
    metric, base = protocol["metric"], protocol["baseline"]
    alpha = protocol.get("alpha", 0.05)
    primary = protocol.get("test", "permutation")  # permutation | paired_permutation | welch
    table = {name: values_by_seed(runs, protocol, name, metric) for name in protocol["configs"]}

    print(f"Protocol {protocol['name']!r}: {protocol['question']}")
    print(
        f"Metric: {metric}; seeds: {protocol['seeds']}; primary test: {primary}, "
        f"Holm correction, alpha = {alpha}\n"
    )
    print(f"{'config':14s} {'n':>2s} {'mean':>7s} {'std':>5s}   values by seed")
    for name, values in table.items():
        v = list(values.values())
        if not v:
            print(f"{name:14s}  0   (no run yet)")
            continue
        std = statistics.stdev(v) if len(v) > 1 else float("nan")
        shown = " ".join(f"{x:6.2f}" for x in v)
        print(f"{name:14s} {len(v):2d} {statistics.fmean(v):7.2f} {std:5.2f}   {shown}")

    rows = []
    for name, values in table.items():
        if name == base:
            continue
        seeds = sorted(set(values) & set(table[base]))
        if len(seeds) < 2:
            continue
        a = np.array([values[s] for s in seeds])
        b = np.array([table[base][s] for s in seeds])
        est, low, high = bootstrap_ci(a, b, paired=True, rng=np.random.default_rng(0))
        d = a - b
        t_low, t_high = scipy_stats.t.interval(
            0.95, len(d) - 1, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(len(d))
        )
        p_perm = permutation_test(a, b, rng=np.random.default_rng(0))
        p_paired = permutation_test(a, b, paired=True, rng=np.random.default_rng(0))
        p_welch = float(scipy_stats.ttest_ind(a, b, equal_var=False).pvalue)
        p_main = {"permutation": p_perm, "paired_permutation": p_paired, "welch": p_welch}[primary]
        rows.append([name, d, est, low, high, t_low, t_high, p_perm, p_paired, p_welch, p_main])
    if not rows:
        print(
            "\nno comparison: it needs at least 2 seeds per configuration "
            "(the same seeds as the baseline)"
        )
        return
    adjusted = holm([r[-1] for r in rows])

    print(f"\nCompared with {base!r} (difference = config - {base}, in points of {metric}):")
    print(
        f"{'config':14s} {'diff':>6s}  {'bootstrap 95 % CI':18s}{'Student 95 % CI':18s}"
        f"{'p perm':>8s} {'p paired':>8s} {'p Welch':>8s} {'p Holm':>8s}  decision"
    )
    for row, p_holm in zip(rows, adjusted, strict=True):
        name, _, est, low, high, t_low, t_high, p_perm, p_paired, p_welch, _ = row
        decision = "effect" if p_holm < alpha else "no proof"
        print(
            f"{name:14s} {est:+6.2f}  [{low:+6.2f}, {high:+6.2f}]  "
            f"[{t_low:+6.2f}, {t_high:+6.2f}]  "
            f"{fmt_p(p_perm)} {fmt_p(p_paired)} {fmt_p(p_welch)} {fmt_p(p_holm)}  {decision}"
        )
    seeds = sorted(set(table[base]))
    print(f"\nPaired differences by seed (config - {base}), seeds {seeds}:")
    for name, diffs, *_ in rows:
        print(f"{name:14s} " + " ".join(f"{x:+6.2f}" for x in diffs))
    print(f"\nDecision rule (written before the runs): {protocol['decision_rule']}")

    if args.figure:
        draw(protocol, table, rows, Path("results") / f"{protocol['name']}.png")


def draw(protocol: dict, table: dict, rows: list, path: Path) -> None:
    import matplotlib  # noqa: PLC0415 (only the figure needs it)

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    names = list(table)

    def jitter(i: int, k: int) -> list[float]:  # spread the k dots of column i (equal values)
        return [i + 0.06 * (j - (k - 1) / 2) for j in range(k)]

    for i, name in enumerate(names):
        v = list(table[name].values())
        left.scatter(jitter(i, len(v)), v, color="tab:blue", alpha=0.6, s=25)
        if v:
            left.plot([i - 0.25, i + 0.25], [statistics.fmean(v)] * 2, color="black")
    left.set_xticks(range(len(names)), names, rotation=20)
    left.set_ylabel(f"{protocol['metric']} (one dot per seed)")
    left.set_title("Every run, and the mean")
    for i, (_name, diffs, est, low, high, t_low, t_high, *_rest) in enumerate(rows):
        right.scatter(jitter(i, len(diffs)), diffs, color="tab:orange", alpha=0.6, s=25)
        right.errorbar(
            [i - 0.15], [est], yerr=[[est - low], [high - est]], fmt="o", color="black", capsize=4
        )
        right.errorbar(
            [i + 0.15],
            [est],
            yerr=[[est - t_low], [t_high - est]],
            fmt="s",
            color="gray",
            capsize=4,
        )
    right.axhline(0, color="gray", linewidth=1)
    right.set_xticks(range(len(rows)), [r[0] for r in rows], rotation=20)
    right.set_ylabel(f"difference with {protocol['baseline']} (points)")
    right.set_title(
        "Paired differences, one dot per seed\nmean and 95 % CI: bootstrap (black), Student (gray)"
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    print(f"figure: {path}")


if __name__ == "__main__":
    main()
