"""Promote the candidate model to champion, only if it deserves it.

Usage:  uv run python -m maintenance.promote
Rules: the candidate's run had no uncommitted code (git_dirty false), its test recall is at
least promotion.min_recall (an acceptance check), and its CROSS-VALIDATED cost is lower than
the current champion's, on the same data. Models are compared on the validation folds, never
on the test set (P05 §6): the test set only evaluates each model once.
"""

import argparse
from pathlib import Path

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from maintenance.config import load_config


def reasons_to_refuse(client: MlflowClient, name: str, min_recall: float) -> list[str]:
    """Why the candidate must not become champion (an empty list: it may)."""
    candidate = client.get_model_version_by_alias(name, "candidate")
    run = client.get_run(candidate.run_id)
    reasons = []
    if run.data.tags.get("git_dirty") != "false":
        reasons.append("trained from uncommitted code (git_dirty is not false)")
    recall = run.data.metrics["test_recall"]
    if recall < min_recall:
        reasons.append(f"test recall {recall:.3f} < {min_recall}")
    try:
        champion = client.get_model_version_by_alias(name, "champion")
    except MlflowException:  # no champion yet: the first good candidate wins
        return reasons
    if champion.version == candidate.version:
        reasons.append(f"version {candidate.version} is already the champion")
        return reasons
    champion_run = client.get_run(champion.run_id)
    if run.data.tags.get("data_sha256") != champion_run.data.tags.get("data_sha256"):
        reasons.append("trained on other data than the champion: the costs are not comparable")
        return reasons
    cost, champion_cost = run.data.metrics["cv_cost"], champion_run.data.metrics["cv_cost"]
    if cost >= champion_cost:
        reasons.append(
            f"cross-validated cost {cost:.1f} is not lower than the champion's "
            f"{champion_cost:.1f} (version {champion.version})"
        )
    return reasons


def main() -> None:
    parser = argparse.ArgumentParser(description="Promote the candidate model to champion.")
    parser.add_argument("--config", type=Path, default=Path("conf/train.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    client = MlflowClient()
    name = config.registered_model
    candidate = client.get_model_version_by_alias(name, "candidate")
    reasons = reasons_to_refuse(client, name, config.min_recall)
    if reasons:
        print(f"version {candidate.version} NOT promoted:")
        for reason in reasons:
            print(f"  - {reason}")
        raise SystemExit(1)
    client.set_registered_model_alias(name, "champion", candidate.version)
    print(f"version {candidate.version} promoted: {name}@champion")


if __name__ == "__main__":
    main()
