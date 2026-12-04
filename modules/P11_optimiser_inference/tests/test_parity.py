"""Tests of P11.10 (katas/parity.py): comparing a reference and a candidate model.

Oracles: np.allclose and np.argmax on crafted logits; a hand-built ONNX graph (MatMul + Add,
an input not named "images") checked against NumPy; a small CNN with BatchNorm exported by
torch.onnx.export and checked while the model is left in training mode."""

import warnings

import numpy as np
import onnx
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def logits(seed=0, n=8, c=6):
    return np.random.default_rng(seed).normal(0, 3, (n, c))


def test_identical_outputs(kata):
    ref = logits()
    got = kata("parity").compare_outputs(ref, ref.copy())
    want = {"max_abs": 0.0, "max_rel": 0.0, "allclose": True, "agreement": 1.0, "flips": []}
    if got != want:
        fail(f"deux sorties identiques : attendu {want}, obtenu {got}")


def test_small_noise_and_a_flip(kata):
    ref = logits(1)
    cand = ref + 1e-5
    row = 3
    top2 = np.argsort(ref[row])[-2:]  # [second class, first class]
    cand[row, top2[0]] = ref[row, top2[1]] + 0.5  # the second class overtakes the first
    got = kata("parity").compare_outputs(ref, cand, atol=1e-4, rtol=1e-3)
    want_abs = float(np.abs(cand - ref).max())
    if got["max_abs"] != pytest.approx(want_abs):
        fail(f"max_abs : attendu {want_abs:.5f}, obtenu {got['max_abs']}")
    if got["max_rel"] != pytest.approx(want_abs / np.abs(ref).max()):
        fail(f"max_rel : attendu max_abs / max(|référence|) = {want_abs / np.abs(ref).max():.5f}, "
             f"obtenu {got['max_rel']}")  # fmt: skip
    if got["allclose"] is not bool(np.allclose(cand, ref, atol=1e-4, rtol=1e-3)):
        fail(f"allclose : attendu {np.allclose(cand, ref, atol=1e-4, rtol=1e-3)} "
             f"(règle de np.allclose), obtenu {got['allclose']}")  # fmt: skip
    if got["flips"] != [row] or got["agreement"] != pytest.approx(7 / 8):
        fail(f"une classe prédite changée, ligne {row} sur 8 : attendu flips [{row}] et "
             f"agreement 0.875, obtenu {got['flips']} et {got['agreement']}")  # fmt: skip


def test_close_within_tolerance(kata):
    ref = logits(2)
    cand = ref * (1 + 5e-4)
    got = kata("parity").compare_outputs(ref, cand, atol=1e-6, rtol=1e-3)
    if got["allclose"] is not True:
        fail("écart relatif de 5e-4, rtol = 1e-3 : attendu allclose True (atol + rtol × "
             f"|référence|), obtenu {got['allclose']}")  # fmt: skip


def test_tensors_and_nan(kata):
    ref = torch.tensor(logits(3), dtype=torch.float32, requires_grad=True)
    cand = ref.detach().clone()
    cand[0, 0] = float("nan")
    got = kata("parity").compare_outputs(ref, cand)
    if got["allclose"] is not False:
        fail(f"un NaN dans le candidat : attendu allclose False, obtenu {got['allclose']}")
    for key, kind in [("max_abs", float), ("agreement", float), ("allclose", bool)]:
        if not isinstance(got[key], kind):
            fail(f"{key} : attendu un {kind.__name__} Python, obtenu {type(got[key]).__name__}")


def test_shapes_are_checked(kata, expect_error):
    m = kata("parity")
    expect_error(ValueError, lambda: m.compare_outputs(logits(n=4), logits(n=5)),
                 "formes (4, 6) et (5, 6)")  # fmt: skip
    expect_error(ValueError, lambda: m.compare_outputs(np.zeros(6), np.zeros(6)),
                 "deux tableaux à une dimension")  # fmt: skip


def linear_onnx(path):
    rng = np.random.default_rng(4)
    w = rng.normal(size=(5, 3)).astype(np.float32)
    b = rng.normal(size=(3,)).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", ["pixels", "W"], ["h"]),
            helper.make_node("Add", ["h", "B"], ["scores"]),
        ],
        "linear",
        [helper.make_tensor_value_info("pixels", TensorProto.FLOAT, ["n", 5])],
        [helper.make_tensor_value_info("scores", TensorProto.FLOAT, ["n", 3])],
        [numpy_helper.from_array(w, "W"), numpy_helper.from_array(b, "B")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, path)
    return w, b


def test_ort_run_uses_the_input_of_the_model(kata, tmp_path):
    w, b = linear_onnx(tmp_path / "linear.onnx")
    x = np.random.default_rng(5).normal(size=(7, 5)).astype(np.float32)
    got = kata("parity").ort_run(tmp_path / "linear.onnx", x)
    if not isinstance(got, np.ndarray) or got.shape != (7, 3):
        fail(f"ort_run sur un modèle (n, 5) -> (n, 3) avec 7 lignes : attendu un tableau NumPy "
             f"(7, 3), obtenu {type(got).__name__} {getattr(got, 'shape', '')}")  # fmt: skip
    if not np.allclose(got, x @ w + b, atol=1e-5):
        fail("ort_run : attendu x @ W + B, obtenu d'autres valeurs")


def test_check_export_puts_the_model_in_eval_mode(kata, tmp_path):
    torch.manual_seed(6)
    model = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(),
                          nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 6))  # fmt: skip
    model.train()
    with torch.no_grad():  # some training steps: running statistics far from the batch ones
        for _ in range(5):
            model(torch.randn(16, 3, 12, 12) * 3 + 1)
    model.eval()
    path = tmp_path / "cnn.onnx"
    x = torch.randn(9, 3, 12, 12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(model, (x,), path, dynamo=True, verbose=False,
                          dynamic_shapes=({0: torch.export.Dim("batch")},))  # fmt: skip
    model.train()  # left in training mode by mistake: check_export must not be fooled
    got = kata("parity").check_export(model, path, x)
    if got["allclose"] is not True or got["agreement"] != 1.0:
        fail(f"check_export d'un CNN exporté correctement, modèle laissé en mode entraînement : "
             f"attendu allclose True et agreement 1.0, obtenu {got['allclose']} et "
             f"{got['agreement']} (max_abs {got['max_abs']:.3g})")  # fmt: skip
