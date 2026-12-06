"""The provided code: configuration, measure, quantization, traffic tools (green from J1)."""

import base64
import json
import subprocess
import sys

import numpy as np
import pytest

from trivision_serve import SHAPE
from trivision_serve.bench import measure
from trivision_serve.canary import version_key
from trivision_serve.config import load_budget, load_objectives
from trivision_serve.load import report
from trivision_serve.traffic import bodies

BUDGET = """
model:
  threads: 2
  p99_ms: 5
  min_accuracy: 0.85
  max_accuracy_drop: 0.01
  min_agreement: 0.98
  max_rss_mb: 300
service:
  period_days: 30
  availability: 0.995
  latency_ms: 50
  latency_target: 0.99
"""


def test_the_budget_file(tmp_path):
    path = tmp_path / "budget.yaml"
    path.write_text(BUDGET)
    budget = load_budget(path)
    assert budget.threads == 2 and isinstance(budget.threads, int) and budget.p99_ms == 5.0
    assert load_objectives(path).availability == 0.995
    path.write_text(BUDGET.replace("p99_ms: 5", "p99_ms: null"))
    with pytest.raises(ValueError, match="model.p99_ms is missing or null"):
        load_budget(path)
    path.write_text(BUDGET.replace("min_agreement: 0.98", "min_agreement: 98"))
    with pytest.raises(ValueError, match="share"):
        load_budget(path)
    path.write_text(BUDGET.replace("availability: 0.995", "availability: 1"))
    with pytest.raises(ValueError, match="below 1"):
        load_objectives(path)


def test_measure_a_model_folder(model_folder, images):
    labels = np.arange(len(images)) % 6
    measures, logits = measure(model_folder, 1, images, labels, iters=30)
    assert logits.shape == (len(images), 6)
    assert measures["threads"] == 1 and measures["iters"] == 30
    assert 0 < measures["p50_ms"] <= measures["p99_ms"]
    assert measures["accuracy"] == pytest.approx((logits.argmax(1) == labels).mean(), abs=1e-4)
    assert measures["peak_rss_mb"] > 10 and "logical CPUs" in measures["machine"]


def test_quantize_a_model_folder(tmp_path, model_folder, images):
    data = tmp_path / "data"
    data.mkdir()
    np.savez(data / "calib.npz", images=images, labels=np.zeros(len(images), dtype=np.int64))
    (model_folder / "export.json").write_text(json.dumps({"kind": "export"}))
    out = tmp_path / "int8"
    command = [sys.executable, "-m", "trivision_serve.quantize", str(model_folder), "--out",
               str(out), "--data", str(data), "--calib", "12"]  # fmt: skip
    subprocess.run(command, check=True, capture_output=True)
    assert {p.name for p in out.iterdir()} == {"model.onnx", "reference.npz", "export.json"}
    lineage = json.loads((out / "export.json").read_text())
    assert lineage["kind"] == "quantize" and lineage["parent"] == {"kind": "export"}


def test_traffic_bodies_and_darkening(tmp_path, images):
    np.savez(tmp_path / "val.npz", images=images, labels=np.zeros(len(images), dtype=np.int64))
    normal, dark = bodies(tmp_path), bodies(tmp_path, darken=0.5)
    assert len(normal) == len(images)

    def decode(payload: bytes) -> np.ndarray:
        raw = base64.b64decode(json.loads(payload)["image"])
        return np.frombuffer(raw, dtype=np.uint8).reshape(SHAPE)

    assert np.array_equal(decode(normal[3]), images[3])
    assert decode(dark[3]).mean() == pytest.approx(images[3].mean() * 0.5, rel=0.01)


def test_versions_sort_by_number():
    assert sorted(["v10", "?", "v9", "v2"], key=version_key) == ["v2", "v9", "v10", "?"]


def test_load_report(capsys):
    results = [(i / 10, 200 if i % 4 else 503, 5.0 + i) for i in range(40)]
    report(results, elapsed=4.2, rate=10, seconds=4)
    out = capsys.readouterr().out
    assert "40 requests | 200: 30 (75.0%), 503: 10 (25.0%)" in out
    assert "0-1 s p50" in out and "served: 7 successful answers/s" in out
