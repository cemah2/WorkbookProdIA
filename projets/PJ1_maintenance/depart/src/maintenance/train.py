"""Train, evaluate once on the test set, and record everything in MLflow.

Usage (from the root of the project):
    uv run python -m maintenance.train                 # MLflow server (MLFLOW_TRACKING_URI)
    uv run python -m maintenance.train --kind logreg   # the baseline, for comparison
    uv run python -m maintenance.train --local model   # no MLflow server: a model folder
"""

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import mlflow
import sklearn

from maintenance.config import TrainConfig, load_config
from maintenance.data import download, load_raw, remove_model_dir, sha256_of, split
from maintenance.model import TRUSTED_TYPES, build_pipeline, evaluate, tune_threshold
from maintenance.schema import FEATURES, TARGET, validate


def git_info() -> dict[str, str]:
    """The commit of the code, and whether the working copy had uncommitted changes (P05 §3)."""

    def git(*args: str) -> str:
        done = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
        return done.stdout.strip()

    return {
        "git_commit": git("rev-parse", "HEAD") or "unknown",
        "git_dirty": "true" if git("status", "--porcelain") else "false",
    }


def train_and_evaluate(config: TrainConfig, data_dir: Path) -> tuple[object, float, dict, dict]:
    """Data, validation, split, threshold tuning, single evaluation on the test set."""
    csv_path = download(data_dir)
    df = validate(load_raw(csv_path))  # stops here if a single rule is broken
    train, test = split(df, config.test_size, config.seed)
    model, threshold, cv_cost = tune_threshold(
        build_pipeline(config.model, config.seed),
        train[FEATURES],
        train[TARGET].to_numpy(),
        config.cost,
        folds=config.cv_folds,
        seed=config.seed,
    )
    scores = {
        "cv_cost": cv_cost,
        **evaluate(model, threshold, test[FEATURES], test[TARGET].to_numpy(), config.cost),
    }
    tags = {
        "data_sha256": sha256_of(csv_path),
        **git_info(),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
    }
    return model, threshold, scores, tags


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the predictive maintenance model.")
    parser.add_argument("--config", type=Path, default=Path("conf/train.yaml"))
    parser.add_argument("--kind", choices=["hgb", "logreg"], help="override model.kind")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--local", type=Path, help="write a model folder here, without MLflow")
    args = parser.parse_args()
    overrides = {"kind": args.kind} if args.kind else {}
    config = load_config(args.config, **overrides)

    start = time.perf_counter()
    model, threshold, scores, tags = train_and_evaluate(config, args.data)
    elapsed = time.perf_counter() - start
    metadata = {"threshold": threshold, "model_kind": config.model.kind}
    summary = (
        f"{config.model.kind}: threshold {threshold:.3f}, test average precision "
        f"{scores['average_precision']:.3f}, recall {scores['recall']:.3f}, precision "
        f"{scores['precision']:.3f}, cost {scores['cost']:.0f} "
        f"({scores['missed_failures']:.0f} missed, {scores['needless_inspections']:.0f} "
        f"needless, out of {scores['failures']:.0f} failures); cross-validated cost "
        f"{scores['cv_cost']:.1f} per fold; {elapsed:.1f} s"
    )
    print(summary)  # before saving: even if the save fails, the scores are shown

    if args.local is not None:  # for the CI and the tests: no server, a plain model folder
        remove_model_dir(args.local)  # save_model refuses to write into an existing folder
        mlflow.sklearn.save_model(
            model,
            str(args.local),
            serialization_format="skops",
            skops_trusted_types=TRUSTED_TYPES,
            metadata=metadata,
        )
        version = {"name": "local", "version": "dev", "alias": None, "run_id": None}
        (args.local / "version.json").write_text(json.dumps(version, indent=2) + "\n")
        print(f"model folder written to {args.local}/")
        return

    # TODO (J2): record the run in MLflow (P05 §3 and §5), then register the model.
    # 1. mlflow.set_experiment(config.experiment), then a run named
    #    f"{config.model.kind}-seed{config.seed}" with the tags computed above;
    # 2. log the parameters (kind, learning_rate, max_iter, max_leaf_nodes, seed, test_size,
    #    cv_folds, the two costs) and the metrics: threshold, cv_cost, and each other score
    #    prefixed with test_ (test_recall, test_cost...): promote.py reads cv_cost and
    #    test_recall;
    # 3. log the model with mlflow.sklearn.log_model, as in the --local branch above
    #    (skops, TRUSTED_TYPES, metadata), plus registered_model_name=config.registered_model;
    # 4. put the alias "candidate" on the new version (MlflowClient), and print the run id and
    #    the version number.
    raise NotImplementedError("PJ1 J2: log the run in MLflow")


if __name__ == "__main__":
    main()
