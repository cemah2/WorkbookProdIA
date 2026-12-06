"""Contract of the release gate: sha256_of, check_budget, build_manifest, verify_artifacts (J2)."""

import hashlib
import json
import shutil

import pytest

from trivision_serve.release import (
    SHIPPED_FILES,
    build_manifest,
    check_budget,
    sha256_of,
    verify_artifacts,
)


def good_measures(**changes):
    measures = {"threads": 2, "p99_ms": 3.2, "accuracy": 0.889, "agreement": 0.992,
                "peak_rss_mb": 180.0, "p50_ms": 1.5, "machine": "test CPU"}  # fmt: skip
    measures.update(changes)
    return measures


# --- sha256_of ---------------------------------------------------------------------------------


def test_sha256_of_matches_hashlib(tmp_path):
    empty = tmp_path / "empty"
    empty.write_bytes(b"")
    assert sha256_of(empty) == hashlib.sha256(b"").hexdigest()
    big = tmp_path / "big"
    data = bytes(range(256)) * 20_000  # 5 MB: several chunks of 1 MiB
    big.write_bytes(data)
    assert sha256_of(big) == hashlib.sha256(data).hexdigest()


# --- check_budget ------------------------------------------------------------------------------


def test_a_candidate_within_budget_passes(budget):
    assert check_budget(good_measures(), budget, reference_accuracy=0.892) == []


def test_each_rule_has_its_line(budget):
    assert check_budget(good_measures(p99_ms=6.123), budget, 0.892) == [
        "p99 latency 6.12 ms > 5.00 ms"
    ]
    assert check_budget(good_measures(agreement=0.9761), budget, 0.892) == [
        "agreement 0.976 < 0.980"
    ]
    assert check_budget(good_measures(peak_rss_mb=812.4), budget, 0.892) == [
        "peak memory 812 MB > 300 MB"
    ]
    assert check_budget(good_measures(accuracy=0.87), budget, 0.892) == [
        "accuracy 0.870 < 0.882 (reference 0.892 - 0.010)"
    ]


def test_the_floor_and_the_order_of_the_lines(budget):
    worst = good_measures(p99_ms=9.0, accuracy=0.84, agreement=0.9, peak_rss_mb=301)
    assert check_budget(worst, budget, 0.892) == [
        "p99 latency 9.00 ms > 5.00 ms",
        "accuracy 0.840 < 0.850 (floor)",
        "accuracy 0.840 < 0.882 (reference 0.892 - 0.010)",
        "agreement 0.900 < 0.980",
        "peak memory 301 MB > 300 MB",
    ]


def test_a_value_equal_to_its_limit_passes(budget):
    # 0.892 - 0.01 is 0.8820000000000001 in floating point: 0.882 must still pass
    exact = good_measures(p99_ms=5.0, accuracy=0.882, agreement=0.98, peak_rss_mb=300.0)
    assert check_budget(exact, budget, 0.892) == []


def test_missing_measures_and_wrong_threads(budget):
    for key in ("threads", "p99_ms", "accuracy", "agreement", "peak_rss_mb"):
        measures = good_measures()
        del measures[key]
        with pytest.raises(ValueError, match=f"missing measure: {key}"):
            check_budget(measures, budget, 0.892)
    with pytest.raises(ValueError, match="measured with 4 threads, the budget is for 2"):
        check_budget(good_measures(threads=4), budget, 0.892)


# --- build_manifest ----------------------------------------------------------------------------


def test_build_manifest(model_folder, budget):
    measures = good_measures()
    lineage = {"weights_sha256": "ab" * 32, "serve_commit": "1234abc"}
    manifest = build_manifest("v3", model_folder, measures, budget, [], lineage)
    assert list(manifest) == ["version", "verdict", "violations", "files", "measures",
                              "budget", "lineage"]  # fmt: skip
    assert manifest["version"] == "v3" and manifest["verdict"] == "pass"
    assert manifest["violations"] == []
    assert list(manifest["files"]) == list(SHIPPED_FILES)
    for name in SHIPPED_FILES:
        data = (model_folder / name).read_bytes()
        assert manifest["files"][name] == {"sha256": hashlib.sha256(data).hexdigest(),
                                           "bytes": len(data)}  # fmt: skip
    assert manifest["measures"] == measures and manifest["lineage"] == lineage
    assert manifest["budget"]["p99_ms"] == 5.0 and manifest["budget"]["threads"] == 2
    json.dumps(manifest)  # ready to be written as JSON
    measures["p99_ms"] = 99.0
    assert manifest["measures"]["p99_ms"] == 3.2, "the manifest must hold a copy"


def test_build_manifest_of_a_failed_candidate(model_folder, budget):
    violations = ["agreement 0.976 < 0.980"]
    manifest = build_manifest("v12", model_folder, good_measures(), budget, violations, {})
    assert manifest["verdict"] == "fail" and manifest["violations"] == violations
    assert manifest["violations"] is not violations


@pytest.mark.parametrize("version", ["1", "v0", "v01", "v2-int8", "V2", "v", "v2 "])
def test_build_manifest_refuses_bad_versions(model_folder, budget, version):
    with pytest.raises(ValueError):
        build_manifest(version, model_folder, good_measures(), budget, [], {})


def test_build_manifest_needs_the_shipped_files(model_folder, budget):
    (model_folder / "reference.npz").unlink()
    with pytest.raises(ValueError, match="reference.npz is missing"):
        build_manifest("v1", model_folder, good_measures(), budget, [], {})


# --- verify_artifacts --------------------------------------------------------------------------


def manifest_of(folder, budget, verdict_lines=()):
    manifest = build_manifest("v1", folder, good_measures(), budget, list(verdict_lines), {})
    return json.loads(json.dumps(manifest))  # as read back from manifest.json


def test_a_folder_that_matches_its_manifest(model_folder, budget):
    manifest = manifest_of(model_folder, budget)
    (model_folder / "manifest.json").write_text(json.dumps(manifest))  # an extra file: ignored
    assert verify_artifacts(manifest, model_folder) == []


def test_missing_resized_and_modified_files(model_folder, budget, tmp_path):
    manifest = manifest_of(model_folder, budget)
    other = tmp_path / "other"
    shutil.copytree(model_folder, other)
    (other / "reference.npz").unlink()
    assert verify_artifacts(manifest, other) == ["reference.npz: missing"]

    with open(other / "model.onnx", "ab") as file:
        file.write(b"\0")
    size = manifest["files"]["model.onnx"]["bytes"]
    assert verify_artifacts(manifest, other) == [
        f"model.onnx: {size + 1} bytes, expected {size}",
        "reference.npz: missing",
    ]

    shutil.copy(model_folder / "reference.npz", other / "reference.npz")
    data = bytearray((model_folder / "model.onnx").read_bytes())
    data[-1] ^= 0xFF  # same size, one byte changed
    (other / "model.onnx").write_bytes(bytes(data))
    got = hashlib.sha256(bytes(data)).hexdigest()
    want = manifest["files"]["model.onnx"]["sha256"]
    assert verify_artifacts(manifest, other) == [
        f"model.onnx: SHA-256 {got[:12]}..., expected {want[:12]}..."
    ]


def test_a_failed_model_or_an_empty_manifest_is_refused(model_folder, budget):
    failed = manifest_of(model_folder, budget, ["p99 latency 6.00 ms > 5.00 ms"])
    assert verify_artifacts(failed, model_folder) == [
        "verdict is 'fail': this model did not pass the release gate"
    ]
    empty = {"version": "v1", "verdict": "pass", "files": {}}
    assert verify_artifacts(empty, model_folder) == ["the manifest lists no files"]
    assert verify_artifacts({"version": "v1"}, model_folder) == [
        "verdict is None: this model did not pass the release gate",
        "the manifest lists no files",
    ]
