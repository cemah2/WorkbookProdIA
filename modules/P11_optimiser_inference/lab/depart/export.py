"""Export a TriVision model to ONNX, then check it against PyTorch (P11 lab, step B).

    python export.py --kind teacher --weights best.pt --out models/teacher.onnx
    python export.py --kind teacher --weights best.pt --out models/teacher_f32in.onnx \\
        --input-dtype float32          # for TensorRT (step H): float pixels 0..255
    python export.py --kind student --weights students/trinet_kd.pt --out models/kd.onnx

The graph takes ``images`` (N, 3, 96, 128), N free, and returns ``logits`` (N, 6). The check
uses YOUR katas P11.10 (check_export, ort_run) on validation images.
"""

import argparse
import collections
import sys
import time
import warnings
from pathlib import Path

import models
import numpy as np
import onnx
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "katas"))  # your katas
from parity import check_export, ort_run  # noqa: E402


def export_onnx(model: torch.nn.Module, path: Path, input_dtype: str = "uint8") -> float:
    """Export ``model`` (eval mode) with a free batch dimension; return the seconds it took."""
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = torch.uint8 if input_dtype == "uint8" else torch.float32
    example = torch.randint(0, 256, (2, 3, models.HEIGHT, models.WIDTH)).to(dtype)
    model.eval()
    started = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the exporter's FutureWarnings say nothing about us
        torch.onnx.export(
            model,
            (example,),
            path,
            input_names=["images"],
            output_names=["logits"],
            dynamic_shapes=({0: torch.export.Dim("batch")},),
            dynamo=True,
            external_data=False,  # one file (fine under 2 GB): no .data file to forget
            verbose=False,
        )
    return time.perf_counter() - started


def describe(path: Path) -> None:
    """Size, inputs and outputs, and the operators of the graph, most frequent first."""
    graph = onnx.load(str(path)).graph
    ops = collections.Counter(node.op_type for node in graph.node)
    print(f"{path}: {path.stat().st_size / 1e6:.1f} MB, {len(graph.node)} nodes")
    for value in (*graph.input, *graph.output):
        shape = [d.dim_param or d.dim_value for d in value.type.tensor_type.shape.dim]
        kind = onnx.TensorProto.DataType.Name(value.type.tensor_type.elem_type)
        print(f"  {value.name}: {kind} {shape}")
    print("  operators: " + ", ".join(f"{op} {n}" for op, n in ops.most_common()))


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a TriVision model to ONNX and check it")
    parser.add_argument("--kind", choices=["teacher", "student"], default="teacher")
    parser.add_argument("--weights", type=Path, help="best.pt of PJ2, or a student's weights")
    parser.add_argument("--out", type=Path, default=Path("models/teacher.onnx"))
    parser.add_argument("--input-dtype", choices=["uint8", "float32"], default="uint8")
    parser.add_argument("--cache", type=Path, default=Path("/data/trivision/cache_128x96.pt"))
    args = parser.parse_args()

    model = models.load(args.kind, args.weights)
    seconds = export_onnx(model, args.out, args.input_dtype)
    print(f"exported in {seconds:.1f} s (torch {torch.__version__}, dynamo exporter)")
    describe(args.out)

    images, _ = models.val_set(args.cache)
    batch = images[:64] if args.input_dtype == "uint8" else images[:64].float()
    report = check_export(model, args.out, batch)
    print(f"parity on 64 validation images: max_abs {report['max_abs']:.2e}, "
          f"max_rel {report['max_rel']:.2e}, allclose {report['allclose']}, "
          f"agreement {report['agreement']:.3f}")  # fmt: skip
    for n in (1, 7):
        out = ort_run(args.out, batch[:n].numpy())
        finite = bool(np.isfinite(out).all())
        print(f"batch of {n}: logits {out.shape}, {out.dtype}, finite {finite}")


if __name__ == "__main__":
    main()
