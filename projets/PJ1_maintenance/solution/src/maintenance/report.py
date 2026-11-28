"""The tables of MODEL_CARD.md: where the served model fails, and how calibrated it is.

Usage:  uv run python -m maintenance.report --model model
Every figure of the model card comes from this script (test set of conf/train.yaml).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from maintenance.api import load_model_dir
from maintenance.config import load_config
from maintenance.data import download, load_raw, split
from maintenance.schema import FEATURES, LEAKY, MACHINE_TYPES, TARGET

SCORE_BINS = [0.0, 0.01, 0.04, 0.2, 0.5, 0.9, 1.0001]


def recall_with_interval(detected: int, failures: int) -> str:
    """'58/68 = 0.853 (95 % Wilson interval 0.750–0.918)'."""
    if failures == 0:
        return "no failure"
    low, high = binomtest(detected, failures).proportion_ci(method="wilson")
    return f"{detected}/{failures} = {detected / failures:.3f} (95 % Wilson {low:.3f}–{high:.3f})"


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the tables of the model card.")
    parser.add_argument("--model", type=Path, default=Path("model"))
    parser.add_argument("--config", type=Path, default=Path("conf/train.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    config = load_config(args.config)
    model, threshold, version = load_model_dir(args.model)
    _, test = split(load_raw(download(args.data)), config.test_size, config.seed)
    score = model.predict_proba(test[FEATURES])[:, 1]
    alarm = score >= threshold
    failure = test[TARGET].to_numpy() == 1
    print(f"{version}, threshold {threshold:.4f}, {len(test)} test readings")
    print(f"recall: {recall_with_interval(int((alarm & failure).sum()), int(failure.sum()))}")

    print("\nBy failure cause (among the failures where the mode is 1):")
    for mode in LEAKY:
        among = failure & (test[mode].to_numpy() == 1)
        print(f"  {mode.upper()}: {int(alarm[among].sum())}/{int(among.sum())} detected")
    no_mode = failure & (test[LEAKY].sum(axis=1).to_numpy() == 0)
    print(f"  no mode: {int(alarm[no_mode].sum())}/{int(no_mode.sum())} detected")

    print("\nBy product type:")
    for kind in MACHINE_TYPES:
        group = test["type"].to_numpy() == kind
        detected, failures = int((alarm & failure & group).sum()), int((failure & group).sum())
        needless = int((alarm & ~failure & group).sum())
        print(f"  {kind}: {detected}/{failures} detected, {needless} needless inspections")

    print("\nCalibration (score range: readings, real failure rate, mean score):")
    bins = pd.cut(score, SCORE_BINS, right=False)
    for interval, rows in pd.Series(failure).groupby(bins, observed=True):
        scores = score[np.asarray(bins == interval)]
        print(
            f"  [{interval.left:g}, {min(interval.right, 1):g}): {len(rows):5d}, "
            f"{100 * rows.mean():5.1f} %, {scores.mean():.3f}"
        )


if __name__ == "__main__":
    main()
