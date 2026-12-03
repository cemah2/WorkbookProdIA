"""Send a finished run folder to MLflow: from the VM dev, or later for a run made on Kaggle.

    python -m trivision.tracking runs/<name>              # the run: params, metrics, tags, files
    python -m trivision.tracking runs/<name> --eval test  # add eval_test/ to the same MLflow run

The tracking server comes from the MLFLOW_TRACKING_URI variable (an SSH tunnel to the MLflow
server of the homelab). A Kaggle notebook cannot reach the homelab, which exposes nothing on
the Internet: its run folder is downloaded, then logged from dev with the same command.
"""

import argparse
import csv
import json
from pathlib import Path

import mlflow

from trivision.config import load_config

EPOCH_METRICS = (
    "train_loss", "train_accuracy", "val_loss", "val_accuracy", "lr", "images_per_second",
    "data_share", "seconds",
)  # fmt: skip
ARTIFACTS = ("config.yaml", "run.json", "history.csv", "summary.json", "best.pt")
RUN_ID_FILE = "mlflow_run_id.txt"


def log_run(run_dir: str | Path, experiment: str | None = None) -> str:
    """Log a finished run folder as ONE new MLflow run; return its run id.

    - the run is named after the folder; experiment: ``experiment``, else the configuration's
      ``tracking.experiment``;
    - parameters: ``Config.flat()`` of ``config.yaml`` (``"train.lr"``, …);
    - tags: every key of ``run.json`` (``git_commit``, ``git_dirty``, ``cache_sha256``, …);
    - metrics: each column of ``EPOCH_METRICS`` of every line of ``history.csv``, with
      ``step=epoch``; then, once (no step), ``best_val_accuracy``, ``median_images_per_second``
      and ``train_seconds``, from ``summary.json``'s ``best_val_accuracy``,
      ``images_per_second`` and ``train_seconds``;
    - artifacts: the files of ``ARTIFACTS`` (``last.pt`` stays on disk: it only serves to
      resume);
    - finally the run id is written to ``run_dir/mlflow_run_id.txt``.

    Raises:
        ValueError: if the run is not finished (no ``summary.json``) or was already logged
            (``mlflow_run_id.txt`` exists): logging it twice would make two runs of one.
    """
    run_dir = Path(run_dir)
    if not (run_dir / "summary.json").exists():
        raise ValueError(f"{run_dir}: no summary.json, the run is not finished")
    if (run_dir / RUN_ID_FILE).exists():
        run_id = (run_dir / RUN_ID_FILE).read_text().strip()
        raise ValueError(f"{run_dir} was already logged (MLflow run {run_id})")
    cfg = load_config(run_dir / "config.yaml")
    tags = json.loads((run_dir / "run.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())
    with open(run_dir / "history.csv", newline="") as handle:
        history = list(csv.DictReader(handle))
    mlflow.set_experiment(experiment or cfg.tracking.experiment)
    with mlflow.start_run(run_name=run_dir.name) as run:
        mlflow.log_params(cfg.flat())
        mlflow.set_tags(tags)
        for row in history:
            metrics = {name: float(row[name]) for name in EPOCH_METRICS}
            mlflow.log_metrics(metrics, step=int(row["epoch"]))
        mlflow.log_metrics({
            "best_val_accuracy": float(summary["best_val_accuracy"]),
            "median_images_per_second": float(summary["images_per_second"]),
            "train_seconds": float(summary["train_seconds"]),
        })  # fmt: skip
        for name in ARTIFACTS:
            mlflow.log_artifact(str(run_dir / name))
        run_id = run.info.run_id
    (run_dir / RUN_ID_FILE).write_text(run_id + "\n")
    return run_id


def log_evaluation(run_dir: str | Path, split: str) -> None:
    """Provided: add eval_<split>/ (metrics and files) to the MLflow run of ``log_run``."""
    run_dir = Path(run_dir)
    if not (run_dir / RUN_ID_FILE).exists():
        raise ValueError(f"{run_dir} is not in MLflow yet: python -m trivision.tracking {run_dir}")
    if not (run_dir / f"eval_{split}" / "metrics.json").exists():
        raise ValueError(f"{run_dir} has no eval_{split}/ yet: "
                         f"python -m trivision.evaluate {run_dir} --split {split}")  # fmt: skip
    run_id = (run_dir / RUN_ID_FILE).read_text().strip()
    metrics = json.loads((run_dir / f"eval_{split}" / "metrics.json").read_text())
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({f"{split}_accuracy": metrics["accuracy"],
                            f"{split}_loss": metrics["loss"]})  # fmt: skip
        mlflow.log_artifacts(str(run_dir / f"eval_{split}"), artifact_path=f"eval_{split}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--eval", choices=["val", "test"], help="add eval_<split>/ to the run")
    parser.add_argument("--experiment", help="default: tracking.experiment of the run")
    args = parser.parse_args(argv)
    if args.eval:
        log_evaluation(args.run_dir, args.eval)
        print(f"{args.run_dir}/eval_{args.eval} added to its MLflow run")
    else:
        print(f"MLflow run {log_run(args.run_dir, args.experiment)}")


if __name__ == "__main__":
    main()
