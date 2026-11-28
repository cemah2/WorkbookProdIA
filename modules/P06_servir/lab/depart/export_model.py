"""P06 lab, step B: export from the MLflow registry the model that an alias points to.

Usage (on the VM dev, tunnel services-mlflow open, MLFLOW_TRACKING_URI set: P05 lab, B6):
    python export_model.py                      # trivision-digits@champion -> model/
    python export_model.py --alias champion --out model
"""

import argparse
import json
import shutil
from pathlib import Path

import mlflow
from mlflow import MlflowClient


def export(name: str, alias: str, out: Path) -> dict[str, str]:
    """Download the version that name@alias points to into out/, with a version.json file."""
    version = MlflowClient().get_model_version_by_alias(name, alias)
    if out.exists():
        shutil.rmtree(out)  # never mix the files of two versions
    # Download by version NUMBER, not by alias: the alias could move between the two calls.
    mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{name}/{version.version}", dst_path=str(out)
    )
    info = {"name": name, "version": version.version, "alias": alias, "run_id": version.run_id}
    (out / "version.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export a registered model to a folder.")
    parser.add_argument("--name", default="trivision-digits")
    parser.add_argument("--alias", default="champion")
    parser.add_argument("--out", type=Path, default=Path("model"))
    args = parser.parse_args()
    info = export(args.name, args.alias, args.out)
    files = sorted(p.name for p in args.out.iterdir())
    print(f"{info['name']}@{info['alias']} = version {info['version']} (run {info['run_id']})")
    print(f"exported to {args.out}/: {', '.join(files)}")
