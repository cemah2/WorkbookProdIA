"""Quantize a model folder to int8 with ONNX Runtime: a new candidate folder (J2; P11 §3).

    uv run python -m trivision_serve.quantize artifacts/fp32 --out artifacts/int8
    uv run python -m trivision_serve.quantize artifacts/fp32 --out artifacts/int8-tensor \\
        --per-tensor

STATIC quantization in the QDQ format (QuantizeLinear and DequantizeLinear nodes mark where
values go to int8 and back): the ranges of the activations are measured once on the
calibration images (``data/calib.npz``, training images only). Defaults: weights per channel
in int8, activations in uint8 (U8S8), the variant P11 found fastest on a CPU with VNNI;
measure yours, the gate decides. The new folder holds ``model.onnx``, ``reference.npz`` and
``export.json``, whose lineage points to the float32 folder it comes from.
"""

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from trivision_serve.data import file_sha256, load_images


class CalibrationImages:
    """The calibration batches, 16 images at a time (ONNX Runtime's CalibrationDataReader)."""

    def __init__(self, images: np.ndarray, batch: int = 16) -> None:
        self.batches = iter([images[i : i + batch] for i in range(0, len(images), batch)])

    def get_next(self) -> dict[str, np.ndarray] | None:
        batch = next(self.batches, None)
        return None if batch is None else {"images": batch}


def main() -> None:
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    parser = argparse.ArgumentParser(description="A float32 model folder -> an int8 one")
    parser.add_argument("source", type=Path, help="a model folder with model.onnx in float32")
    parser.add_argument("--out", type=Path, required=True, help="the new model folder")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--per-tensor", action="store_true", help="one scale per weight tensor")
    parser.add_argument("--activations", choices=["uint8", "int8"], default="uint8")
    parser.add_argument("--method", choices=["minmax", "entropy", "percentile"], default="minmax")
    parser.add_argument("--calib", type=int, default=256, help="calibration images (<= 256)")
    args = parser.parse_args()
    if (args.out / "model.onnx").exists():
        parser.error(f"{args.out}/model.onnx exists: choose another folder (never overwrite)")
    args.out.mkdir(parents=True, exist_ok=True)

    class Reader(CalibrationImages, CalibrationDataReader):
        pass

    images, _ = load_images(args.data / "calib.npz")
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        prepared = Path(tmp) / "pre.onnx"
        quant_pre_process(args.source / "model.onnx", prepared)  # shapes inferred, fused
        quantize_static(
            prepared,
            args.out / "model.onnx",
            Reader(images[: args.calib]),
            quant_format=QuantFormat.QDQ,
            per_channel=not args.per_tensor,
            activation_type=QuantType.QUInt8 if args.activations == "uint8" else QuantType.QInt8,
            weight_type=QuantType.QInt8,
            calibrate_method={
                "minmax": CalibrationMethod.MinMax,
                "entropy": CalibrationMethod.Entropy,
                "percentile": CalibrationMethod.Percentile,
            }[args.method],
        )
    seconds = time.perf_counter() - started
    shutil.copy(args.source / "reference.npz", args.out / "reference.npz")
    parent = json.loads((args.source / "export.json").read_text(encoding="utf-8"))
    granularity = "tensor" if args.per_tensor else "channel"
    lineage = {
        "kind": "quantize",
        "source": str(args.source),
        "source_model_sha256": file_sha256(args.source / "model.onnx"),
        "precision": f"int8 static QDQ, weights int8 per {granularity}, "
        f"activations {args.activations}",
        "calibration": {"images": min(args.calib, len(images)), "method": args.method},
        "parent": parent,
    }
    (args.out / "export.json").write_text(json.dumps(lineage, indent=2) + "\n", encoding="utf-8")
    size = (args.out / "model.onnx").stat().st_size / 1e6
    print(f"{args.out}/model.onnx: {size:.1f} MB in {seconds:.1f} s; {lineage['precision']}; "
          f"calibration {lineage['calibration']['images']} images, {args.method}")  # fmt: skip


if __name__ == "__main__":
    main()
