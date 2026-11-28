"""Tests of P05.9 (modules/P05_experiences/katas/tracking.py): one MLflow run.

MLflow writes into a temporary folder (an SQLite file and an "mlruns" folder): no server.
The oracle is MLflow itself, read back with MlflowClient."""

import os

import pytest
import yaml
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

mlflow = pytest.importorskip(
    "mlflow", reason="MLflow nécessaire (uv pip install -r requirements.txt)"
)
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
# MLflow 3.18 still uses a loader option that SQLAlchemy 2.1 deprecates: not our concern here.
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

CONFIG = {
    "seed": 0,
    "data": {"test_size": 0.25},
    "model": {"C": 0.5, "max_iter": 300, "penalty": None},
}


@pytest.fixture
def store(tmp_path, monkeypatch):
    """A local MLflow store in tmp_path (the artifacts go to tmp_path/mlruns)."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    yield f"sqlite:///{tmp_path / 'mlflow.db'}"
    if mlflow.active_run() is not None:  # never leave a run open for the next test
        mlflow.end_run()


@pytest.fixture
def fitted():
    X, y = load_digits(return_X_y=True)
    return LogisticRegression(C=0.5, max_iter=300).fit(X[:400], y[:400]), X[400:450]


def test_flatten_params(kata):
    flat = kata("tracking").flatten_params(
        {
            "seed": 0,
            "model": {"n_estimators": 100, "depth": {"max": None}},
            "tags": [1, 2],
            "empty": {},
        }
    )
    expected = {"seed": 0, "model.n_estimators": 100, "model.depth.max": None, "tags": [1, 2]}
    if flat != expected:
        pytest.fail(f"flatten_params : attendu {expected}, obtenu {flat}", pytrace=False)


def test_run_is_recorded(kata, store, fitted):
    model, X_new = fitted
    run_id = kata("tracking").log_training_run(
        CONFIG,
        {"test_accuracy": 0.97, "train_accuracy": 1.0},
        model,
        tracking_uri=store,
        experiment="p05-kata",
        run_name="logreg-c05",
        tags={"git_commit": "1a2b3c4"},
    )
    client = mlflow.MlflowClient(store)
    run = client.get_run(run_id)
    expected_params = {
        "seed": "0",
        "data.test_size": "0.25",
        "model.C": "0.5",
        "model.max_iter": "300",
        "model.penalty": "None",
    }
    if run.data.params != expected_params:
        pytest.fail(
            f"paramètres du run : attendu {expected_params}, obtenu {run.data.params}",
            pytrace=False,
        )
    if run.data.metrics != {"test_accuracy": 0.97, "train_accuracy": 1.0}:
        pytest.fail(
            f"métriques du run : attendu test_accuracy 0.97 et train_accuracy 1.0, "
            f"obtenu {run.data.metrics}",
            pytrace=False,
        )
    if run.data.tags.get("git_commit") != "1a2b3c4" or run.info.run_name != "logreg-c05":
        pytest.fail(
            f"nom et tags : attendu logreg-c05 et git_commit=1a2b3c4, obtenu {run.info.run_name} "
            f"et {run.data.tags.get('git_commit')}",
            pytrace=False,
        )
    experiment = client.get_experiment(run.info.experiment_id)
    if experiment.name != "p05-kata" or run.info.status != "FINISHED":
        pytest.fail(
            f"expérience et statut : attendu p05-kata et FINISHED, obtenu {experiment.name} et "
            f"{run.info.status}",
            pytrace=False,
        )


def test_config_and_model_are_artifacts(kata, store, fitted, tmp_path):
    model, X_new = fitted
    run_id = kata("tracking").log_training_run(
        CONFIG, {"test_accuracy": 0.97}, model, tracking_uri=store, experiment="p05-kata"
    )
    client = mlflow.MlflowClient(store)
    names = [a.path for a in client.list_artifacts(run_id)]
    if "config.yaml" not in names:
        pytest.fail(f"artefacts du run : attendu config.yaml, obtenu {names}", pytrace=False)
    local = client.download_artifacts(run_id, "config.yaml", str(tmp_path))
    with open(local) as f:
        saved = yaml.safe_load(f)
    if saved != CONFIG:
        pytest.fail(f"contenu de config.yaml : attendu {CONFIG}, obtenu {saved}", pytrace=False)
    try:
        loaded = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    except Exception as exc:  # noqa: BLE001 (any failure means: no model named "model")
        pytest.fail(
            "modèle runs:/<run_id>/model : attendu un modèle enregistré, obtenu "
            f"{type(exc).__name__}",
            pytrace=False,
        )
    if (loaded.predict(X_new) != model.predict(X_new)).any():
        pytest.fail(
            "modèle rechargé : attendu les mêmes prédictions, obtenu d'autres", pytrace=False
        )


def test_forest_needs_trusted_types(kata, store):
    X, y = load_digits(return_X_y=True)
    forest = RandomForestClassifier(n_estimators=5, random_state=0).fit(X[:300], y[:300])
    run_id = kata("tracking").log_training_run(
        {"seed": 0},
        {"test_accuracy": 0.9},
        forest,
        tracking_uri=store,
        experiment="p05-kata",
        trusted_types=["sklearn.tree._tree.Tree"],
    )
    loaded = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
    if (loaded.predict(X[300:320]) != forest.predict(X[300:320])).any():
        pytest.fail(
            "forêt rechargée : attendu les mêmes prédictions, obtenu d'autres", pytrace=False
        )


def test_failure_closes_the_run(kata, store, fitted):
    model, _ = fitted
    try:
        kata("tracking").log_training_run(
            CONFIG, {"test_accuracy": "high"}, model, tracking_uri=store, experiment="p05-kata"
        )
    except NotImplementedError:
        raise
    except Exception:  # noqa: BLE001 (MLflow refuses a metric that is not a number)
        pass
    else:
        pytest.fail(
            "métrique 'high' (du texte) : attendu une exception de MLflow, obtenu aucune",
            pytrace=False,
        )
    left_open = mlflow.active_run()
    if left_open is not None:
        pytest.fail(
            f"après l'erreur : attendu aucun run ouvert, obtenu le run {left_open.info.run_id}",
            pytrace=False,
        )
    runs = mlflow.search_runs(experiment_names=["p05-kata"], output_format="list")
    statuses = [r.info.status for r in runs]
    if statuses != ["FAILED"]:
        pytest.fail(f"statut du run : attendu ['FAILED'], obtenu {statuses}", pytrace=False)
