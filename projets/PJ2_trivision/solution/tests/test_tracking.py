"""Contract of log_run (milestone J2): a real MLflow store in a temporary folder, no server."""

import mlflow
import pytest
from mlflow import MlflowClient

from trivision import train
from trivision.tracking import log_run

from .conftest import fast_overrides


@pytest.fixture
def store(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    mlflow.create_experiment("pj2-test", artifact_location=str(tmp_path / "artifacts"))
    yield MlflowClient(uri)
    mlflow.set_tracking_uri(None)


@pytest.fixture
def finished_run(tiny_root, tmp_path, config_path):
    return train.main(["--config", str(config_path),
                       *fast_overrides(tiny_root, tmp_path / "runs", "logged",
                                       **{"train.epochs": 3})])  # fmt: skip


def test_log_run(store, finished_run):
    run_id = log_run(finished_run, experiment="pj2-test")
    run = store.get_run(run_id)
    assert run.info.run_name == "logged"
    assert run.data.params["train.epochs"] == "3" and run.data.params["model.name"] == "trinet"
    for tag in ("git_commit", "git_dirty", "cache_sha256", "torch_version", "world_size"):
        assert tag in run.data.tags, f"tag {tag} missing"
    val = store.get_metric_history(run_id, "val_accuracy")
    assert sorted(m.step for m in val) == [1, 2, 3], "one value per epoch, step = epoch"
    speed = store.get_metric_history(run_id, "images_per_second")
    assert sorted(m.step for m in speed) == [1, 2, 3], "the summary must not add a 4th point"
    assert {"best_val_accuracy", "median_images_per_second", "train_seconds"} <= set(
        run.data.metrics
    )
    files = {f.path for f in store.list_artifacts(run_id)}
    assert {"config.yaml", "run.json", "history.csv", "summary.json", "best.pt"} <= files
    assert "last.pt" not in files
    assert (finished_run / "mlflow_run_id.txt").read_text().strip() == run_id


def test_refuses_twice_and_unfinished(store, finished_run):
    log_run(finished_run, experiment="pj2-test")
    with pytest.raises(ValueError):
        log_run(finished_run, experiment="pj2-test")
    (finished_run / "mlflow_run_id.txt").unlink()
    (finished_run / "summary.json").unlink()
    with pytest.raises(ValueError):
        log_run(finished_run, experiment="pj2-test")
