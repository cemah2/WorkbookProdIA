"""Shared fixtures: a tiny ONNX model folder (no PJ2 model, no real data), and a budget."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from trivision_serve import SHAPE
from trivision_serve.config import ModelBudget


def tiny_onnx(path: Path, seed: int = 0) -> None:
    """A stand-in for the TriVision model with the same interface: uint8 ``images``
    (N, 3, 96, 128) -> float32 ``logits`` (N, 6): the mean of each channel, times a 3 x 6
    matrix. Built node by node with onnx.helper (a few kilobytes, no PyTorch)."""
    weights = np.random.default_rng(seed).normal(size=(3, 6)).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("Cast", ["images"], ["pixels"], to=TensorProto.FLOAT),
            helper.make_node("ReduceMean", ["pixels", "axes"], ["means"], keepdims=0),
            helper.make_node("Div", ["means", "scale"], ["scaled"]),
            helper.make_node("MatMul", ["scaled", "weights"], ["logits"]),
        ],
        "tiny",
        [helper.make_tensor_value_info("images", TensorProto.UINT8, ["N", *SHAPE])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["N", 6])],
        initializer=[
            helper.make_tensor("axes", TensorProto.INT64, [2], [2, 3]),
            helper.make_tensor("scale", TensorProto.FLOAT, [], [255.0]),
            helper.make_tensor("weights", TensorProto.FLOAT, [3, 6], weights.ravel().tolist()),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_manifest(folder: Path, version: str = "v1", verdict: str = "pass") -> dict:
    """A manifest for ``folder``, written by hand (not by your build_manifest)."""
    files = {name: {"sha256": digest(folder / name), "bytes": (folder / name).stat().st_size}
             for name in ("model.onnx", "reference.npz")}  # fmt: skip
    manifest = {"version": version, "verdict": verdict, "violations": [], "files": files,
                "measures": {}, "budget": {}, "lineage": {}}  # fmt: skip
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


@pytest.fixture
def model_folder(tmp_path: Path) -> Path:
    """A model folder WITHOUT manifest: model.onnx (tiny) and reference.npz."""
    folder = tmp_path / "model"
    folder.mkdir()
    tiny_onnx(folder / "model.onnx")
    rng = np.random.default_rng(1)
    np.savez(folder / "reference.npz", brightness=rng.uniform(0.4, 0.8, 500),
             contrast=rng.uniform(0.1, 0.3, 500))  # fmt: skip
    return folder


@pytest.fixture
def budget() -> ModelBudget:
    return ModelBudget(threads=2, p99_ms=5.0, min_accuracy=0.85, max_accuracy_drop=0.01,
                       min_agreement=0.98, max_rss_mb=300.0)  # fmt: skip


@pytest.fixture
def images() -> np.ndarray:
    """Twelve random camera images (uint8, (12, 3, 96, 128))."""
    return np.random.default_rng(2).integers(0, 256, (12, *SHAPE), dtype=np.uint8)
