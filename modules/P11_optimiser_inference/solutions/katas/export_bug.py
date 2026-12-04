"""P11 · An ONNX export that the inference server cannot use (P11.12).

The serving team tried the model exported by ``export_for_serving`` and sent back two
errors from ONNX Runtime:

- with the photos of the camera, sent as they come (uint8), one or several:
  ``[ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Unexpected input data type. Actual:
  (tensor(uint8)) , expected: (tensor(float))``
- after converting them to float32, with a batch of 8 photos:
  ``[ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Got invalid dimensions for input: images for
  the following indices index: 0 Got: 8 Expected: 1``

Reproduce both errors first (P11.12 in 02_exercices.md), then fix ``export_for_serving``
without changing its signature, and run the tests:
    python -m pytest modules/P11_optimiser_inference/tests/test_export_bug.py -q
"""

from pathlib import Path

import torch
from torch import nn


def export_for_serving(
    model: nn.Module, path: str | Path, *, height: int = 96, width: int = 128
) -> Path:
    """Export ``model`` to the ONNX file ``path`` for an inference server; return ``Path(path)``.

    ``model`` takes uint8 images of shape (N, 3, height, width), the photos as the camera
    sends them, and returns logits (N, C): its first operation converts and normalizes the
    pixels. The server sends batches of ANY size N >= 1, in uint8. The ONNX file must have
    one input named ``"images"`` (uint8, first dimension free) and one output named
    ``"logits"``; the model is exported in evaluation mode.
    """
    model.eval()
    # Bug 2: the example fixes the input type of the graph. A float example gave a float
    # input; the server sends uint8, so the example must be uint8 too.
    example = torch.randint(0, 256, (2, 3, height, width), dtype=torch.uint8)
    torch.onnx.export(
        model,
        (example,),
        path,
        input_names=["images"],
        output_names=["logits"],
        # Bug 1: without dynamic_shapes, every dimension is fixed to the example's (batch 1).
        # One entry per input of forward, {dimension: Dim}: dimension 0 is free.
        dynamic_shapes=({0: torch.export.Dim("batch")},),
        dynamo=True,
    )
    return Path(path)
