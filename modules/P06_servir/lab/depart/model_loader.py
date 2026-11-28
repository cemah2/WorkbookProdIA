"""P06 lab: the loader of the API, which reads the model exported by export_model.py.

It needs neither MLflow nor the network: only scikit-learn, skops and PyYAML (the image of
step D stays small). It is a loader in the sense of your kata P06.10: loader() returns
(model, model_version).
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import sklearn
import skops.io as sio
import yaml


def local_loader(model_dir: Path) -> Callable[[], tuple[Any, str]]:
    """Return a loader for the MLflow model folder model_dir (MLmodel, model.skops...)."""

    def load() -> tuple[Any, str]:
        flavor = yaml.safe_load((model_dir / "MLmodel").read_text())["flavors"]["sklearn"]
        # A model trained with another scikit-learn may predict differently, or not load.
        if flavor["sklearn_version"] != sklearn.__version__:
            raise RuntimeError(
                f"model trained with scikit-learn {flavor['sklearn_version']}, "
                f"but this environment has {sklearn.__version__}"
            )
        # skops refuses any type it does not know, except those listed (P05 §5).
        model = sio.load(
            model_dir / flavor["pickled_model"], trusted=flavor.get("skops_trusted_types", [])
        )
        # The forest was saved with n_jobs=-1 (all the cores for each predict): in a server
        # with several workers, one core per prediction is faster (lab, step E).
        if "n_jobs" in model.get_params():
            model.set_params(n_jobs=1)
        info = json.loads((model_dir / "version.json").read_text())
        return model, f"{info['name']}/{info['version']}"

    return load
