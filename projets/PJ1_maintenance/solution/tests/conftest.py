"""Shared test data: a small synthetic dataset and a small model folder (no download)."""

import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

from maintenance.config import CostConfig, ModelConfig
from maintenance.model import TRUSTED_TYPES, build_pipeline, tune_threshold
from maintenance.schema import FEATURES, LEAKY, TARGET


def synthetic_readings(n: int, seed: int = 0) -> pd.DataFrame:
    """Readings that look like AI4I's, with a failure rule the model can learn."""
    rng = np.random.default_rng(seed)
    air = rng.normal(300, 2, n)
    df = pd.DataFrame(
        {
            "udi": np.arange(1, n + 1),
            "type": rng.choice(["L", "M", "H"], n, p=[0.6, 0.3, 0.1]),
            "air_temperature_k": air,
            "process_temperature_k": air + rng.normal(10, 1, n),
            "rotational_speed_rpm": rng.normal(1540, 180, n).round(),
            "torque_nm": rng.normal(40, 10, n).clip(4, 77),
            "tool_wear_min": rng.integers(0, 250, n).astype(float),
        }
    )
    overstrain = df["torque_nm"] * df["tool_wear_min"] > 9000
    df[TARGET] = overstrain.astype(int)
    for mode in LEAKY:
        df[mode] = 0
    df["osf"] = df[TARGET]
    return df


@pytest.fixture(scope="session")
def readings() -> pd.DataFrame:
    return synthetic_readings(600)


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory, readings) -> Path:
    """A model folder like the one maintenance.export writes (MLmodel, skops, version.json)."""
    model, threshold, _ = tune_threshold(
        build_pipeline(ModelConfig(max_iter=30), seed=0),
        readings[FEATURES],
        readings[TARGET].to_numpy(),
        CostConfig(),
        folds=3,
        seed=0,
    )
    folder = tmp_path_factory.mktemp("models") / "model"
    mlflow.sklearn.save_model(
        model,
        str(folder),
        serialization_format="skops",
        skops_trusted_types=TRUSTED_TYPES,
        metadata={"threshold": threshold},
    )
    version = {"name": "pj1-maintenance", "version": "7", "alias": "champion", "run_id": "x"}
    (folder / "version.json").write_text(json.dumps(version))
    return folder
