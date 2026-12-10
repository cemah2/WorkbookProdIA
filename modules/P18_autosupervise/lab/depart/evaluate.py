"""P18 lab · Evaluate a frozen representation with few labels: linear probe and k-NN (provided).

    python evaluate.py --random                              # an untrained TriNet encoder
    python evaluate.py --encoder runs/simclr.pt              # the encoder trained by SimCLR
    python evaluate.py --features embeddings/dinov2-small.pt # embeddings of a foundation model

It uses YOUR katas ``standardize``, ``linear_probe`` and ``knn_classify`` (P18.9), imported
from ``../katas`` or from this folder.

For each fraction of labels (``--fractions``, default 10 % and 100 %): a stratified subset of
the training images keeps its labels (``label_subset``, seed 0), the others are ignored; the
probe's weight decay is chosen by 5-fold cross-validation ON THAT SUBSET ONLY (grid 1e-4 to
1e-1); the probe and the k-NN (k = 20, tau = 0.07, DINO's defaults; k = the subset size if
smaller) are then measured once on the 378 validation images. Nothing is tuned on the
validation images, so their accuracy is an honest estimate (one seed, one subset: about
± 2 points of noise, see the fiche §5).

Each result is printed and appended to ``--results`` (one JSON object per line), which
``plot_labels.py`` reads.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "katas"))

from evaluation import knn_classify, linear_probe, standardize  # noqa: E402  (your kata P18.9)
from trivision_data import CLASSES, DEFAULT_DATA, label_subset, load_cache  # noqa: E402

GRID = (1e-4, 1e-3, 1e-2, 1e-1)


def stratified_folds(labels: torch.Tensor, k: int, seed: int = 0) -> torch.Tensor:
    """A fold number in [0, k) for each row, each class spread evenly over the folds."""
    generator = torch.Generator().manual_seed(seed)
    folds = torch.empty(len(labels), dtype=torch.long)
    for c in labels.unique():
        ids = torch.nonzero(labels == c).flatten()
        ids = ids[torch.randperm(len(ids), generator=generator)]
        folds[ids] = torch.arange(len(ids)) % k
    return folds


def probe_accuracy(x_train, y_train, x_test, y_test, weight_decay: float) -> float:
    x_train, x_test = standardize(x_train, x_test)
    probe = linear_probe(x_train, y_train, len(CLASSES), weight_decay=weight_decay)
    with torch.no_grad():
        return float((probe(x_test).argmax(dim=1) == y_test).float().mean())


def choose_weight_decay(x: torch.Tensor, y: torch.Tensor, k: int = 5) -> tuple[float, dict]:
    """The weight decay of the grid with the best mean accuracy over k folds of (x, y)."""
    folds = stratified_folds(y, k)
    scores = {}
    for wd in GRID:
        accs = [
            probe_accuracy(x[folds != f], y[folds != f], x[folds == f], y[folds == f], wd)
            for f in range(k)
        ]
        scores[wd] = sum(accs) / k
    best = max(GRID, key=lambda wd: (scores[wd], wd))  # ties: the stronger regularization
    return best, scores


def evaluate(name: str, feats: dict, labels: dict, fractions, results: Path | None) -> list[dict]:
    rows = []
    for fraction in fractions:
        started = time.perf_counter()
        ids = label_subset(labels["train"], fraction)
        x, y = feats["train"][ids], labels["train"][ids]
        wd, scores = choose_weight_decay(x, y)
        probe = probe_accuracy(x, y, feats["val"], labels["val"], wd)
        k = min(20, len(ids))
        pred = knn_classify(x, y, feats["val"], k=k, temperature=0.07, num_classes=len(CLASSES))
        knn = float((pred == labels["val"]).float().mean())
        row = {
            "representation": name,
            "fraction": fraction,
            "labeled": len(ids),
            "dim": feats["train"].shape[1],
            "probe_val": probe,
            "knn_val": knn,
            "weight_decay": wd,
            "cv": {str(k_): round(v, 4) for k_, v in scores.items()},
            "seconds": round(time.perf_counter() - started, 1),
        }
        rows.append(row)
        print(
            f"{name:22s} {fraction:5.0%} labels ({len(ids):4d} images): linear probe "
            f"{probe:6.1%} (weight decay {wd:g}), k-NN {knn:6.1%}  [{row['seconds']:.0f} s]",
            flush=True,
        )
        if results is not None:
            results.parent.mkdir(parents=True, exist_ok=True)
            with open(results, "a") as handle:
                handle.write(json.dumps(row) + "\n")
    return rows


def encoder_features(checkpoint: Path | None, width: int, data: dict, seed: int = 0) -> dict:
    from models import encoder  # noqa: PLC0415
    from simclr import representations  # noqa: PLC0415

    if checkpoint is None:
        torch.manual_seed(seed)
        enc = encoder(width)  # random weights: what a network "knows" before any training
    else:
        saved = torch.load(checkpoint, weights_only=True)
        enc = encoder(saved["width"])
        enc.load_state_dict(saved["encoder"])
    return {part: representations(enc, data[part][0]) for part in ("train", "val")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--random", action="store_true", help="an untrained TriNet encoder")
    source.add_argument("--encoder", type=Path, help="a checkpoint written by simclr.py")
    source.add_argument("--features", type=Path, help="embeddings written by embed.py")
    parser.add_argument("--name", help="the name in the results (default: from the source)")
    parser.add_argument("--width", type=int, default=32, help="for --random")
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.1, 1.0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--results", type=Path, default=Path("runs/results.jsonl"))
    args = parser.parse_args()

    data = load_cache(args.data)
    labels = {part: data[part][1] for part in ("train", "val")}
    if args.features is not None:
        saved = torch.load(args.features, weights_only=True)
        feats = {part: saved[part] for part in ("train", "val")}
        for part in ("train", "val"):
            if len(saved[part]) != len(labels[part]):
                raise SystemExit(
                    f"{args.features}: {len(saved[part])} {part} images instead of "
                    f"{len(labels[part])} (a test file made with embed.py --limit?)"
                )
            if not torch.equal(saved[f"{part}_labels"], labels[part]):
                raise SystemExit(
                    f"{args.features}: the {part} labels do not follow the split order"
                )
        name = args.name or args.features.stem
    elif args.encoder is not None:
        feats = encoder_features(args.encoder, args.width, data)
        name = args.name or args.encoder.stem
    else:
        feats = encoder_features(None, args.width, data)
        name = args.name or "random TriNet"
    evaluate(name, feats, labels, args.fractions, args.results)


if __name__ == "__main__":
    main()
