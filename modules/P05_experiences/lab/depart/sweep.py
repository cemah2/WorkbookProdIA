"""P05 lab, step E: an Optuna search, recorded in MLflow, then the final model. (P05.14)

Usage (the tunnel to MLflow open, MLFLOW_TRACKING_URI set):
    python sweep.py                 # 30 trials (quick mode)
    python sweep.py --trials 100    # complete mode
"""

from __future__ import annotations

import argparse
import os
import time

import mlflow
import mlflow.sklearn
import optuna
from sklearn.ensemble import RandomForestClassifier

# The lab's own modules: common first (it makes ../katas importable), then your katas.
# isort: off
from common import TRUSTED_TYPES, data_fingerprint, environment, git_info, load_data, split
from search import make_objective  # your kata P05.10
from seeds import seed_everything  # your kata P05.7
# isort: on

EXPERIMENT = "p05-sweep"
MODEL_NAME = "trivision-digits"


def logged(objective):
    """Wrap an Optuna objective: one nested MLflow run per trial."""

    def run_trial(trial: optuna.Trial) -> float:
        mlflow.start_run(run_name=f"trial-{trial.number:03d}", nested=True)
        try:
            value = objective(trial)
        except optuna.TrialPruned:
            mlflow.log_params(trial.params)
            mlflow.set_tag("optuna_state", "PRUNED")
            mlflow.end_run(status="KILLED")  # stopped on purpose, not a crash
            raise
        except Exception:
            mlflow.end_run(status="FAILED")
            raise
        mlflow.log_params(trial.params)
        mlflow.log_metric("cv_accuracy", value)
        mlflow.set_tag("optuna_state", "COMPLETE")
        mlflow.end_run()
        return value

    return run_trial


def main(n_trials: int, seed: int) -> None:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    seed_everything(seed)
    X, y = load_data()
    X_train, X_test, y_train, y_test = split(X, y, test_size=0.25, seed=seed)
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(EXPERIMENT)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
    )
    tags = {"data_sha256": data_fingerprint(X, y), **git_info(), **environment()}
    start = time.perf_counter()
    with mlflow.start_run(run_name=f"sweep-tpe-{n_trials}", tags=tags):
        mlflow.log_params(
            {"n_trials": n_trials, "seed": seed, "sampler": "TPE", "pruner": "Median"}
        )
        study.optimize(logged(make_objective(X_train, y_train, cv_seed=seed)), n_trials=n_trials)
        states = [t.state.name for t in study.trials]
        n_pruned = states.count("PRUNED")
        mlflow.log_metrics({"best_cv_accuracy": study.best_value, "n_pruned": n_pruned})
        mlflow.log_params({f"best.{k}": v for k, v in study.best_params.items()})
        # Which hyperparameters mattered? (PED-ANOVA, the default of Optuna 5)
        importances = optuna.importance.get_param_importances(study)
        mlflow.log_metrics({f"importance.{k}": v for k, v in importances.items()})
        # The test set is used ONCE, for the chosen model, never to choose it.
        final = RandomForestClassifier(**study.best_params, random_state=seed, n_jobs=-1)
        final.fit(X_train, y_train)
        test_accuracy = float(final.score(X_test, y_test))
        mlflow.log_metric("test_accuracy", test_accuracy)
        info = mlflow.sklearn.log_model(
            final,
            name="model",
            input_example=X_test[:2],
            skops_trusted_types=TRUSTED_TYPES,
            registered_model_name=MODEL_NAME,
        )
    elapsed = time.perf_counter() - start
    mlflow.MlflowClient().set_registered_model_alias(
        MODEL_NAME, "champion", info.registered_model_version
    )
    print(f"{n_trials} trials ({n_pruned} pruned) in {elapsed:.0f} s")
    print(f"best cv_accuracy {study.best_value:.4f} with {study.best_params}")
    print("importances:", {k: round(v, 2) for k, v in importances.items()})
    print(f"test_accuracy of the final model: {test_accuracy:.4f}")
    print(f"registered: {MODEL_NAME} version {info.registered_model_version}, alias champion")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optuna search recorded in MLflow.")
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    main(args.trials, args.seed)
