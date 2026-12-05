"""Do two prediction files agree? (P14 lab, step G)

    python compare.py results/predictions_py_box_numpy.csv results/predictions_cpp.csv

Prints how many frames get the same class, and the largest gap between their logits.
"""

import csv
import sys

import numpy as np


def read(path: str) -> tuple[np.ndarray, np.ndarray]:
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    predicted = np.array([int(r["predicted"]) for r in rows])
    logits = np.array([[float(r[f"logit{k}"]) for k in range(6)] for r in rows])
    return predicted, logits


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    (pred_a, logits_a), (pred_b, logits_b) = read(sys.argv[1]), read(sys.argv[2])
    if len(pred_a) != len(pred_b):
        raise SystemExit(f"{len(pred_a)} rows against {len(pred_b)}: not the same frames")
    same = int((pred_a == pred_b).sum())
    gap = float(np.abs(logits_a - logits_b).max())
    print(f"same class: {same}/{len(pred_a)}; max |logits gap|: {gap:.3g}")


if __name__ == "__main__":
    main()
