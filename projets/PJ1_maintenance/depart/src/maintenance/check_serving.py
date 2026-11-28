"""Replay the test set against a running API: same decisions as the offline evaluation?

A difference means training and serving disagree (a feature computed differently, another
threshold, another model version...). Usage, with the API reachable:
    uv run python -m maintenance.check_serving --url http://127.0.0.1:8010
"""

import argparse
from pathlib import Path

import httpx2
from sklearn.metrics import confusion_matrix

from maintenance.api import MAX_BATCH
from maintenance.config import load_config
from maintenance.data import download, load_raw, split
from maintenance.schema import FEATURES, TARGET


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay the test set against the API.")
    parser.add_argument("--url", default="http://127.0.0.1:8010")
    parser.add_argument("--config", type=Path, default=Path("conf/train.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    config = load_config(args.config)
    _, test = split(load_raw(download(args.data)), config.test_size, config.seed)
    readings = test[FEATURES].to_dict(orient="records")
    decisions = []
    with httpx2.Client(base_url=args.url, timeout=30) as client:
        for start in range(0, len(readings), MAX_BATCH):
            response = client.post(
                "/predict", json={"readings": readings[start : start + MAX_BATCH]}
            )
            response.raise_for_status()
            body = response.json()
            decisions += [p["maintenance_needed"] for p in body["predictions"]]
    _, needless, missed, detected = confusion_matrix(test[TARGET], decisions).ravel()
    cost = config.cost.missed_failure * missed + config.cost.needless_inspection * needless
    print(
        f"{body['model_version']} on {len(readings)} test readings: {missed} missed, "
        f"{needless} needless, {detected} detected out of {missed + detected} failures, "
        f"cost {cost:.0f}"
    )


if __name__ == "__main__":
    main()
