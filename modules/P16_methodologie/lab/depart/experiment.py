"""P16 lab · Run every training of a protocol file, and keep the results (provided).

    python experiment.py protocol_ablation.json --dry-run     # list the runs, train nothing
    python experiment.py protocol_ablation.json               # run what is missing
    python experiment.py protocol_ablation.json --seeds 1     # only some seeds (fast mode)

A protocol (JSON) is written BEFORE the runs (P16 §1): the question, the metric, the configurations
(``common`` settings plus the changes of each configuration), the seeds, the decision rule. Each
finished run is appended to ``results/<name>.jsonl``; a run already there (same configuration
and seed) is skipped, so you can stop with Ctrl+C and start again. With ``"curves": true``, the
loss and gradient norm of every step go to ``curves/<name>/<config>_seed<k>.csv``.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, fields
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from train import RunConfig, train  # noqa: E402
from trivision_data import DEFAULT_CACHE  # noqa: E402

REQUIRED = ("name", "question", "metric", "baseline", "seeds", "common", "configs", "decision_rule")


def load_protocol(path: str | Path) -> dict:
    protocol = json.loads(Path(path).read_text())
    missing = [key for key in REQUIRED if key not in protocol]
    if missing:
        raise SystemExit(f"{path}: missing keys {missing} (a protocol is written before the runs)")
    if protocol["baseline"] not in protocol["configs"]:
        raise SystemExit(f"{path}: the baseline {protocol['baseline']!r} is not in configs")
    known = {f.name for f in fields(RunConfig)} - {"seed"}
    for name, changes in [("common", protocol["common"]), *protocol["configs"].items()]:
        unknown = set(changes) - known
        if unknown:
            raise SystemExit(f"{path}: unknown settings {sorted(unknown)} in {name!r}")
    return protocol


def run_config(protocol: dict, name: str, seed: int) -> RunConfig:
    return RunConfig(**{**protocol["common"], **protocol["configs"][name], "seed": seed})


def load_results(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("protocol")
    parser.add_argument("--seeds", nargs="+", type=int, help="default: the protocol's seeds")
    parser.add_argument("--configs", nargs="+", help="default: every configuration")
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    protocol = load_protocol(args.protocol)
    out = Path("results") / f"{protocol['name']}.jsonl"
    seeds = args.seeds or protocol["seeds"]
    names = args.configs or list(protocol["configs"])
    todo = []
    done = load_results(out)
    for seed in seeds:
        for name in names:
            cfg = asdict(run_config(protocol, name, seed))
            if any(
                r["config"] == name and all(r.get(k) == v for k, v in cfg.items()) for r in done
            ):
                continue
            todo.append((name, seed))
    print(
        f"protocol {protocol['name']!r}: {len(names)} configurations × {len(seeds)} seeds, "
        f"{len(todo)} runs to do → {out}",
        flush=True,
    )
    if args.dry_run:
        for name, seed in todo:
            print(f"  {name} seed {seed}: {asdict(run_config(protocol, name, seed))}")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    for k, (name, seed) in enumerate(todo, 1):
        curve = None
        if protocol.get("curves"):
            curve = Path("curves") / protocol["name"] / f"{name}_seed{seed}.csv"
        result = {"config": name, **train(run_config(protocol, name, seed), args.cache, curve)}
        with open(out, "a") as handle:
            handle.write(json.dumps(result) + "\n")
        diverged = (
            ""
            if result["diverged_at_step"] is None
            else f", DIVERGED at step {result['diverged_at_step']}"
        )
        print(
            f"[{k}/{len(todo)}] {name} seed {seed}: val_acc {result['val_acc']:.2f} %, "
            f"max grad norm {result['max_grad_norm']}, {result['seconds']:.0f} s{diverged}",
            flush=True,
        )


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:  # `... --dry-run | head -3` closed the pipe: not an error
        sys.stderr.close()
