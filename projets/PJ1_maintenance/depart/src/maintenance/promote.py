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

from maintenance.config import load_config


def reasons_to_refuse(client: MlflowClient, name: str, min_recall: float) -> list[str]:
    """Why the candidate (alias "candidate" of the model `name`) must not become champion.

    Return one sentence per broken rule (an empty list: it may be promoted):
    - its run has the tag git_dirty different from "false": a sentence containing
      "uncommitted";
    - its metric test_recall is below min_recall: a sentence containing "recall";
    - there is a champion (alias "champion"; when there is none, get_model_version_by_alias
      raises MlflowException) and:
      - it is the same version: a sentence containing "already", and nothing else to check;
      - the two runs have different tags data_sha256: a sentence containing "other data"
        (costs on different data are not comparable), and nothing else to check;
      - the candidate's metric cv_cost is not strictly lower than the champion's: a sentence
        containing "not lower".
    Models are compared on their cross-validated cost, never on the test set (P05 §6).
    Read the runs with client.get_run(version.run_id).data.tags / .data.metrics.
    """
    raise NotImplementedError("PJ1 J2: reasons_to_refuse")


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
