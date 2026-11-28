"""Contract tests given with the kit: make them pass, then add YOUR tests (see GRILLE.md).

The promotion rules, with a fake MLflow client (no server needed).
"""

from types import SimpleNamespace

from mlflow.exceptions import MlflowException

from maintenance.promote import reasons_to_refuse


class FakeClient:
    def __init__(self, runs: dict, aliases: dict):
        self.runs, self.aliases = runs, aliases

    def get_model_version_by_alias(self, name, alias):
        if alias not in self.aliases:
            raise MlflowException(f"alias {alias} not found")
        version = self.aliases[alias]
        return SimpleNamespace(version=version, run_id=f"run{version}")

    def get_run(self, run_id):
        tags, metrics = self.runs[run_id]
        return SimpleNamespace(data=SimpleNamespace(tags=tags, metrics=metrics))


def run(cost, recall=0.85, dirty="false", data="abc"):
    return ({"git_dirty": dirty, "data_sha256": data}, {"cv_cost": cost, "test_recall": recall})


def test_first_good_candidate_is_promoted():
    client = FakeClient({"run1": run(26.4)}, {"candidate": "1"})
    assert reasons_to_refuse(client, "m", min_recall=0.8) == []


def test_refusals():
    client = FakeClient(
        {"run1": run(26.4), "run2": run(30.2, recall=0.7, dirty="true")},
        {"champion": "1", "candidate": "2"},
    )
    reasons = " | ".join(reasons_to_refuse(client, "m", 0.8))
    assert "uncommitted" in reasons
    assert "recall" in reasons
    assert "not lower" in reasons
