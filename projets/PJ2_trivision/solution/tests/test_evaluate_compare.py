"""The evaluation command and the comparison table (provided code, used in milestone J6)."""

import json

import pytest

from trivision import compare, evaluate, train

from .conftest import fast_overrides


@pytest.fixture
def run_dir(tiny_root, tmp_path, config_path):
    return train.main(["--config", str(config_path),
                       *fast_overrides(tiny_root, tmp_path / "runs", "evaluated")])  # fmt: skip


def test_evaluate_val_then_test_once(run_dir):
    metrics = evaluate.main([str(run_dir)])
    out = run_dir / "eval_val"
    assert {p.name for p in out.iterdir()} >= {"metrics.json", "report.md", "confusion.png"}
    assert metrics["images"] == 18 and sum(map(sum, metrics["confusion"])) == 18
    evaluate.main([str(run_dir), "--split", "test"])
    with pytest.raises(SystemExit):
        evaluate.main([str(run_dir), "--split", "test"])  # the test set serves once
    saved = json.loads((run_dir / "eval_test" / "metrics.json").read_text())
    assert saved["split"] == "test"


def test_compare_table(run_dir):
    text = compare.table([run_dir, run_dir.parent / "missing"])
    rows = [line for line in text.splitlines() if line.startswith("| evaluated")]
    assert len(rows) == 1 and "trinet" in rows[0]
