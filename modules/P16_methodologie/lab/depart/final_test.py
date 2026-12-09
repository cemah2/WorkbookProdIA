"""P16 lab · The test images, once, for the recipe chosen at the end (provided).

    python final_test.py protocol_ablation.json base

Trains the configuration again for each seed of the protocol, this time with ``test=True``, and
prints the validation accuracy (it must be the same as in ``results/<name>.jsonl``: the same
seed on the same machine gives the same run) and the test accuracy. Run it ONCE, after the
decisions: a test set that helps choose is a second validation set (P16 §1).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from experiment import load_protocol, load_results, run_config  # noqa: E402
from train import train  # noqa: E402
from trivision_data import DEFAULT_CACHE  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("protocol")
    parser.add_argument("config")
    parser.add_argument("--cache", default=str(DEFAULT_CACHE))
    args = parser.parse_args()

    protocol = load_protocol(args.protocol)
    if args.config not in protocol["configs"]:
        raise SystemExit(f"unknown configuration {args.config!r}")
    earlier = load_results(Path("results") / f"{protocol['name']}.jsonl")
    tests, out = [], Path("results") / f"{protocol['name']}_test.jsonl"
    for seed in protocol["seeds"]:
        result = train(run_config(protocol, args.config, seed), args.cache, test=True)
        before = [r["val_acc"] for r in earlier if r["config"] == args.config and r["seed"] == seed]
        same = (
            "same as before" if before and before[0] == result["val_acc"] else f"before: {before}"
        )
        print(
            f"{args.config} seed {seed}: val {result['val_acc']:.2f} % ({same}), "
            f"test {result['test_acc']:.2f} %",
            flush=True,
        )
        tests.append(result["test_acc"])
        with open(out, "a") as handle:
            handle.write(json.dumps({"config": args.config, **result}) + "\n")
    print(
        f"test accuracy of {args.config!r}: {statistics.fmean(tests):.2f} ± "
        f"{statistics.stdev(tests):.2f} % (mean ± standard deviation, {len(tests)} seeds)"
    )


if __name__ == "__main__":
    main()
