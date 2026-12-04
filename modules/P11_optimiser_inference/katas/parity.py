"""P11 · Did the export break anything? Compare the outputs of two versions of a model (P11.10).

An exported, compiled or quantized model must give the same answers as the original, up to
a tolerance that depends on what was changed (P11 §6): about 1e-5 for an ONNX export in
float32, much more for int8. Two numbers tell the story: the largest error on the logits,
and the share of images whose predicted class is unchanged. The lab (export.py,
bench_cpu.py) checks every variant of the TriVision model with your functions.

Run the tests (they export a tiny model to ONNX; a few seconds):
    python -m pytest modules/P11_optimiser_inference/tests/test_parity.py -q
"""

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort  # noqa: F401 (you will need it)
import torch
from torch import nn


def compare_outputs(
    reference: Any, candidate: Any, *, atol: float = 1e-4, rtol: float = 1e-3
) -> dict[str, Any]:
    """Compare the logits of a candidate (exported, quantized…) with those of the reference.

    ``reference`` and ``candidate`` are 2-D arrays of logits (N images, C classes): NumPy
    arrays or tensors (a tensor is converted with ``.detach().cpu().numpy()``).

    Returns a dict:
        - ``"max_abs"``: the largest ``|candidate - reference|`` (float);
        - ``"max_rel"``: ``max_abs`` divided by the largest ``|reference|`` (0.0 if the
          reference is all zeros): the error relative to the scale of the logits;
        - ``"allclose"``: True when every element satisfies ``|candidate - reference| <=
          atol + rtol * |reference|`` (the rule of ``np.allclose``) and the candidate has
          no NaN nor infinity;
        - ``"agreement"``: the share of rows whose argmax (predicted class) is the same,
          between 0 and 1 (float);
        - ``"flips"``: the list of the row indices (Python ints, increasing) whose argmax
          differs.

    Raises:
        ValueError: if the two arrays do not have the same shape (the message gives both),
            or are not 2-D.
    """
    raise NotImplementedError("P11.10")


def ort_run(path: str | Path, inputs: np.ndarray) -> np.ndarray:
    """Run the ONNX model ``path`` with ONNX Runtime on the CPU and return its first output.

    Open an ``ort.InferenceSession`` with ``providers=["CPUExecutionProvider"]``, feed
    ``inputs`` to the model's only input, whatever its name (read it from the session:
    ``session.get_inputs()[0].name``), and return the first output, a NumPy array.
    """
    raise NotImplementedError("P11.10")


def check_export(
    model: nn.Module,
    onnx_path: str | Path,
    inputs: torch.Tensor,
    *,
    atol: float = 1e-4,
    rtol: float = 1e-3,
) -> dict[str, Any]:
    """``compare_outputs(PyTorch logits, ONNX Runtime logits)`` for the same ``inputs``.

    The PyTorch side runs ``model`` in evaluation mode (``model.eval()``: BatchNorm with its
    running statistics, no dropout, as in the exported graph) under ``torch.inference_mode()``;
    the ONNX side runs ``ort_run(onnx_path, inputs.numpy())``.
    """
    raise NotImplementedError("P11.10")
