"""Quantize an ONNX model to int8 with ONNX Runtime (P11 lab, step D).

    python quantize_onnx.py models/teacher.onnx                    # every variant below
    python quantize_onnx.py models/teacher.onnx --calib 50 --method percentile
    python quantize_onnx.py models/teacher_f32in.onnx --tensorrt   # for step H (Kaggle)

From ``teacher.onnx`` it writes, next to it:
- ``teacher_pre.onnx``: the graph prepared for quantization (shapes inferred, optimized);
- ``teacher_dyn.onnx``: DYNAMIC quantization: int8 weights; the activations are quantized
  at run time, batch by batch, from their observed range;
- ``teacher_s8_tensor.onnx``, ``teacher_s8_channel.onnx``: STATIC quantization, the ranges
  of the activations measured once on calibration images (training set), weights per tensor
  or per channel; activations and weights in int8 (S8S8);
- ``teacher_u8_channel.onnx``: the same per channel, activations in uint8 (U8S8);
- with ``--tensorrt``: ``*_trt_int8.onnx`` (symmetric int8, what TensorRT accepts) and
  ``*_fp16.onnx`` (float16 inside, float32 inputs and outputs).
The quantized models keep the input and output types of the original file (uint8 images and
float32 logits for teacher.onnx): QuantizeLinear and DequantizeLinear nodes (QDQ) mark where
values go to int8 and back, inside the graph.
"""

import argparse
import collections
import time
from pathlib import Path

import data
import numpy as np
import onnx
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process


class TrainingImages(CalibrationDataReader):
    """Calibration batches: ``count`` training images drawn at random (seed 0), 16 at a time.

    The calibration images come from the TRAINING set: validation and test stay untouched,
    to judge the quantized model honestly.
    """

    def __init__(self, cache: Path, count: int, input_dtype: np.dtype, batch: int = 16) -> None:
        part = data.CachedImages(cache, "train")
        picks = torch.randperm(len(part), generator=torch.Generator().manual_seed(0))[:count]
        images = part.images[picks].numpy().astype(input_dtype)
        self.batches = iter([images[i : i + batch] for i in range(0, len(images), batch)])

    def get_next(self) -> dict[str, np.ndarray] | None:
        batch = next(self.batches, None)
        return None if batch is None else {"images": batch}


def operators(path: Path) -> str:
    ops = collections.Counter(node.op_type for node in onnx.load(str(path)).graph.node)
    return ", ".join(f"{op} {n}" for op, n in ops.most_common(6))


def report(path: Path, seconds: float) -> None:
    print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB in {seconds:.1f} s; {operators(path)}")


def input_dtype(path: Path) -> np.dtype:
    elem = onnx.load(str(path)).graph.input[0].type.tensor_type.elem_type
    return onnx.helper.tensor_dtype_to_np_dtype(elem)


def main() -> None:
    parser = argparse.ArgumentParser(description="int8 versions of an ONNX model")
    parser.add_argument("model", type=Path, help="the float32 ONNX model (export.py)")
    parser.add_argument("--cache", type=Path, default=Path("/data/trivision/cache_128x96.pt"))
    parser.add_argument("--calib", type=int, default=200, help="calibration images")
    parser.add_argument("--method", choices=["minmax", "entropy", "percentile"], default="minmax")
    parser.add_argument("--tensorrt", action="store_true", help="only the TensorRT variants")
    args = parser.parse_args()

    stem, folder = args.model.stem, args.model.parent
    dtype = input_dtype(args.model)
    method = {"minmax": CalibrationMethod.MinMax, "entropy": CalibrationMethod.Entropy,
              "percentile": CalibrationMethod.Percentile}[args.method]  # fmt: skip

    started = time.perf_counter()
    pre = folder / f"{stem}_pre.onnx"
    quant_pre_process(args.model, pre)
    report(pre, time.perf_counter() - started)

    def static(name: str, per_channel: bool, activations: QuantType, extra: dict) -> None:
        out = folder / f"{stem}_{name}.onnx"
        started = time.perf_counter()
        quantize_static(
            pre,
            out,
            TrainingImages(args.cache, args.calib, dtype),
            quant_format=QuantFormat.QDQ,
            per_channel=per_channel,
            activation_type=activations,
            weight_type=QuantType.QInt8,
            calibrate_method=method,
            extra_options=extra,
        )
        report(out, time.perf_counter() - started)

    if args.tensorrt:
        # TensorRT only runs symmetric int8 (zero point 0), activations included.
        static("trt_int8", True, QuantType.QInt8,
               {"ActivationSymmetric": True, "WeightSymmetric": True})  # fmt: skip
        from onnxruntime.transformers.float16 import convert_float_to_float16  # noqa: PLC0415

        started = time.perf_counter()
        half = convert_float_to_float16(onnx.load(str(args.model)), keep_io_types=True)
        out = folder / f"{stem}_fp16.onnx"
        onnx.save(half, str(out))
        report(out, time.perf_counter() - started)
        return

    started = time.perf_counter()
    dyn = folder / f"{stem}_dyn.onnx"
    quantize_dynamic(pre, dyn, weight_type=QuantType.QInt8)
    report(dyn, time.perf_counter() - started)
    print(f"calibration: {args.calib} training images, method {args.method}")
    static("s8_tensor", False, QuantType.QInt8, {})
    static("s8_channel", True, QuantType.QInt8, {})
    static("u8_channel", True, QuantType.QUInt8, {})


if __name__ == "__main__":
    main()
