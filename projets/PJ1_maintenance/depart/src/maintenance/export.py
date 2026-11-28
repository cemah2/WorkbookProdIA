"""Export from the MLflow registry the model an alias points to (as in the lab of P06).

Usage:  uv run python -m maintenance.export                  # pj1-maintenance@champion -> model/
        uv run python -m maintenance.export --version 1      # a given version number
"""

import argparse
import json
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from maintenance.data import remove_model_dir


def export(name: str, alias: str | None, out: Path, number: str | None = None) -> dict[str, str]:
    """Download a version (by its number, or the one name@alias points to) with a version.json.

    The download always uses the version NUMBER: an alias may move while we download.
    """
    client = MlflowClient()
    if number is not None:
        version, alias = client.get_model_version(name, number), None
    else:
        version = client.get_model_version_by_alias(name, alias)
    remove_model_dir(out)
    mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{name}/{version.version}", dst_path=str(out)
    )
    info = {"name": name, "version": str(version.version), "alias": alias, "run_id": version.run_id}
    (out / "version.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a registered model to a folder.")
    parser.add_argument("--name", default="pj1-maintenance")
    parser.add_argument("--alias", default="champion")
    parser.add_argument("--version", help="a version number (instead of the alias)")
    parser.add_argument("--out", type=Path, default=Path("model"))
    args = parser.parse_args()
    info = export(args.name, args.alias, args.out, args.version)
    label = f"@{info['alias']} = " if info["alias"] else " "
    print(f"{info['name']}{label}version {info['version']} -> {args.out}/")


if __name__ == "__main__":
    main()
