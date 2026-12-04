"""Tests of P11.12 (katas/export_bug.py): an export that serves uint8 batches of any size.

Oracle: the PyTorch model itself (eval mode), compared with ONNX Runtime on uint8 batches of
1, 8 and 3 images; the input and output of the ONNX file are read from the session."""

import warnings

import numpy as np
import onnxruntime as ort
import pytest
import torch
from torch import nn


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


class Deployable(nn.Module):
    """uint8 images (N, 3, H, W) -> logits (N, 6): normalization, then a small CNN."""

    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(0)
        self.net = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2), nn.BatchNorm2d(8), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 6),
        )  # fmt: skip

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.net((images.float() / 255 - 0.5) / 0.25)


@pytest.fixture
def exported(kata, tmp_path):
    model = Deployable()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path = kata("export_bug").export_for_serving(model, tmp_path / "model.onnx",
                                                     height=24, width=32)  # fmt: skip
    if path != tmp_path / "model.onnx":
        fail(f"export_for_serving : attendu le chemin {tmp_path / 'model.onnx'}, obtenu {path!r}")
    return model.eval(), ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def test_input_and_output(exported):
    _, session = exported
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if [i.name for i in inputs] != ["images"] or [o.name for o in outputs] != ["logits"]:
        fail(f"noms des entrées et sorties : attendu ['images'] et ['logits'], obtenu "
             f"{[i.name for i in inputs]} et {[o.name for o in outputs]}")  # fmt: skip
    if inputs[0].type != "tensor(uint8)":
        fail(f"type de l'entrée images : attendu tensor(uint8), obtenu {inputs[0].type}")
    first = inputs[0].shape[0]
    if not isinstance(first, str):
        fail(f"première dimension de l'entrée images : attendu une dimension libre (un nom), "
             f"obtenu la valeur fixe {first}")  # fmt: skip
    if inputs[0].shape[1:] != [3, 24, 32]:
        fail(f"autres dimensions de images : attendu [3, 24, 32], obtenu {inputs[0].shape[1:]}")


@pytest.mark.parametrize("n", [1, 8, 3])
def test_serves_uint8_batches_of_any_size(exported, n):
    model, session = exported
    images = torch.randint(0, 256, (n, 3, 24, 32), dtype=torch.uint8,
                           generator=torch.Generator().manual_seed(n))  # fmt: skip
    try:
        got = session.run(None, {"images": images.numpy()})[0]
    except Exception as error:  # noqa: BLE001 (the message of ONNX Runtime is the diagnosis)
        message = " ".join(line.strip() for line in str(error).splitlines()[:2])
        fail(f"batch de {n} image(s) uint8 : attendu des logits, obtenu l'erreur {message}")
    with torch.inference_mode():
        want = model(images).numpy()
    if got.shape != want.shape:
        fail(f"batch de {n} : attendu des logits de forme {want.shape}, obtenu {got.shape}")
    if not np.allclose(got, want, atol=1e-4):
        fail(f"batch de {n} : attendu les logits du modèle PyTorch, obtenu un écart de "
             f"{float(np.abs(got - want).max()):.3g}")  # fmt: skip
