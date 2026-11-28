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
from mlflow import MlflowClient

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

    mlflow.set_experiment(config.experiment)
    with mlflow.start_run(
        run_name=f"{config.model.kind}-seed{config.seed}", tags=tags
    ) as active_run:
        mlflow.log_params(
            {
                "kind": config.model.kind,
                "learning_rate": config.model.learning_rate,
                "max_iter": config.model.max_iter,
                "max_leaf_nodes": config.model.max_leaf_nodes,
                "seed": config.seed,
                "test_size": config.test_size,
                "cv_folds": config.cv_folds,
                "cost_missed_failure": config.cost.missed_failure,
                "cost_needless_inspection": config.cost.needless_inspection,
            }
        )
        mlflow.log_metrics(
            {
                "threshold": threshold,
                "cv_cost": scores["cv_cost"],
                **{f"test_{k}": v for k, v in scores.items() if k != "cv_cost"},
            }
        )
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            serialization_format="skops",
            skops_trusted_types=TRUSTED_TYPES,
            metadata=metadata,
            registered_model_name=config.registered_model,
        )
    # A new version is only a CANDIDATE: maintenance.promote decides if it serves.
    client = MlflowClient()
    client.set_registered_model_alias(
        config.registered_model, "candidate", info.registered_model_version
    )
    print(
        f"run {active_run.info.run_id}: {config.registered_model} version "
        f"{info.registered_model_version}, alias candidate"
    )


if __name__ == "__main__":
    main()
