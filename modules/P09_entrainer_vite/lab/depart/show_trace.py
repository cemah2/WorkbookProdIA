"""Summarize a trace written by fast_train.py --profile, and draw it (P09 lab, step B).

The trace is a JSON file in the "Chrome trace" format: a list of events, each with a name,
a start time "ts" and a duration "dur" (in microseconds). Perfetto (https://ui.perfetto.dev)
shows it interactively; this script prints, for each profiled step, where the time went, and
draws trace.png (one row per level), for a machine without a browser.

    python show_trace.py trace.json
"""

import json
import sys
from collections import Counter


def outermost(events: list[dict]) -> list[dict]:
    """The events not contained in another one (sorted by start, longest first)."""
    kept = []
    for e in sorted(events, key=lambda e: (e["ts"], -e["dur"])):
        if not any(k["ts"] <= e["ts"] and e["ts"] + e["dur"] <= k["ts"] + k["dur"] for k in kept):
            kept.append(e)
    return kept


def family(name: str) -> str:
    if name.startswith("enumerate(DataLoader)"):
        return "DataLoader"
    if name.startswith("autograd::engine::evaluate_function: "):
        return "backward " + name.split(": ")[1].removesuffix("Backward0").removesuffix("Backward1")
    if name.startswith("Optimizer."):
        return "optimizer"
    return "forward " + name.removeprefix("aten::") if name.startswith("aten::") else name


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "trace.json"
    events = [e for e in json.load(open(path))["traceEvents"] if e.get("ph") == "X"]
    steps = sorted(
        (e for e in events if e["name"].startswith("ProfilerStep#")), key=lambda e: e["ts"]
    )
    rows = []
    for step in steps:
        end = step["ts"] + step["dur"]
        inside = [
            e
            for e in events
            if step["ts"] <= e["ts"] and e["ts"] + e["dur"] <= end and e is not step
        ]
        phases = [e for e in inside if e["name"] in ("data", "compute")]
        ops = outermost([e for e in inside if e["name"] not in ("data", "compute")])
        totals = Counter()
        for e in ops:
            totals[family(e["name"])] += e["dur"] / 1e3
        print(f"{step['name']}: {step['dur'] / 1e3:.1f} ms; "
              + "; ".join(f"{p['name']} {p['dur'] / 1e3:.1f} ms" for p in phases))  # fmt: skip
        for name, ms in totals.most_common(8):
            print(f"   {ms:7.1f} ms  {name}")
        rows.append((step, phases, ops))
    draw(rows)


def draw(rows) -> None:
    import matplotlib  # noqa: PLC0415 (only the figure needs it)

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    colors = {"DataLoader": "tab:orange", "data": "tab:orange", "compute": "tab:blue",
              "forward": "tab:green", "backward": "tab:red", "optimizer": "tab:purple"}  # fmt: skip
    origin = rows[0][0]["ts"]
    fig, ax = plt.subplots(figsize=(11, 2.6))
    for step, phases, ops in rows:
        x = (step["ts"] - origin) / 1e3
        ax.broken_barh([(x, step["dur"] / 1e3)], (2, 0.8), color="lightgrey")
        ax.text(x + 2, 2.3, step["name"], fontsize=7)
        for p in phases:
            ax.broken_barh(
                [((p["ts"] - origin) / 1e3, p["dur"] / 1e3)], (1, 0.8), color=colors[p["name"]]
            )
        for e in ops:
            kind = family(e["name"]).split()[0]
            bar = ((e["ts"] - origin) / 1e3, e["dur"] / 1e3)
            ax.broken_barh(
                [bar], (0, 0.8), color=colors.get(kind, "grey"), edgecolor="white", linewidth=0.3
            )
    ax.set_yticks([0.4, 1.4, 2.4], ["operations", "data / compute", "steps"])
    ax.set_xlabel("time (ms)")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=colors[k])
        for k in ("DataLoader", "compute", "forward", "backward", "optimizer")
    ]
    ax.legend(handles, ["DataLoader / data", "compute", "forward ops", "backward ops", "optimizer"],
              fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=5)  # fmt: skip
    fig.tight_layout()
    fig.savefig("trace.png", dpi=110)
    print("figure: trace.png")


if __name__ == "__main__":
    main()
