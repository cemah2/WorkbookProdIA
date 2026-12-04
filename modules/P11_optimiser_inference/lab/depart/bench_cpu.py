"""Measure every version of the TriVision model on this CPU (P11 lab, steps C to G, and I).

    python bench_cpu.py --weights best.pt                       # every variant found
    python bench_cpu.py --weights best.pt --only torch-fp32,ort-fp32 --iters 100
    python bench_cpu.py --list

Each variant runs in its OWN process (a fresh Python), so that its memory peak is its own:
PyTorch, ONNX Runtime and OpenVINO do not load the same libraries. For each one:
- latency p50 / p95 / p99 for batches of 1, 8 and 32 images, and the throughput (YOUR kata
  P11.8, latency_profile);
- the logits of the 378 validation images, compared with those of the reference, PyTorch in
  float32 by default, always measured first (YOUR kata P11.10, compare_outputs): accuracy,
  agreement (same predicted class), largest error of the logits;
- the size of the model file, the time to load it, the peak memory of the process.
The table is printed and saved in results/bench.md and results/bench.csv (rewritten by each
run: copy the table into your answer sheet). A variant whose model file is missing is skipped,
with a line that says so.
"""

import argparse
import csv
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "katas"))  # your katas

# name -> (engine, model file relative to --models, what changes)
VARIANTS = {
    "torch-fp32": ("torch", None, "PyTorch, float32, eager mode"),
    "ort-fp32-noopt": ("ort-noopt", "teacher.onnx", "ONNX Runtime, graph optimizations off"),
    "ort-fp32": ("ort", "teacher.onnx", "ONNX Runtime, float32"),
    "ort-int8-dyn": ("ort", "teacher_dyn.onnx", "int8, dynamic quantization"),
    "ort-int8-tensor": ("ort", "teacher_s8_tensor.onnx", "int8 static, per tensor (S8S8)"),
    "ort-int8-channel": ("ort", "teacher_s8_channel.onnx", "int8 static, per channel (S8S8)"),
    "ort-int8-u8": ("ort", "teacher_u8_channel.onnx", "int8 static, per channel (U8S8)"),
    "ov-fp32": ("ov", "teacher.onnx", "OpenVINO, float32"),
    "ov-int8": ("ov", "teacher_u8_channel.onnx", "OpenVINO, int8 static per channel (U8S8)"),
    "student-plain": ("ort", "student_plain.onnx", "small CNN, trained alone, ORT float32"),
    "student-kd": ("ort", "student_kd.onnx", "small CNN, distilled, ORT float32"),
    "teacher-pruned": ("ort", "teacher_pruned.onnx", "ResNet-18, 70 % of weights at 0, tuned"),
}
BATCHES = (1, 8, 32)


def prepare_inputs(cache: Path, folder: Path) -> None:
    """Save the validation images and labels as NumPy files, for the children."""
    import data  # noqa: PLC0415 (imports torch: only the parent and the torch child need it)

    part = data.CachedImages(cache, "val")
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "val_images.npy", part.images.numpy())
    np.save(folder / "val_labels.npy", part.labels.numpy())


def make_runner(engine: str, path: Path | None, weights: Path | None, threads: int):
    """Load one variant: ``(predict, compile_for, load_seconds, input_dtype)``.

    ``predict(x)`` gives the logits of the NumPy batch ``x``; ``compile_for(b)`` prepares
    OpenVINO for batches of ``b`` images (``None`` for the other engines)."""
    started = time.perf_counter()
    if engine == "torch":
        import models  # noqa: PLC0415 (each engine is imported only by its own child)
        import torch  # noqa: PLC0415

        torch.set_num_threads(threads)
        model = models.teacher(weights)
        dtype = np.uint8

        def predict(x):
            with torch.inference_mode():
                return model(torch.from_numpy(x)).numpy()

        compile_for = None
    elif engine.startswith("ort"):
        import onnxruntime as ort  # noqa: PLC0415

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        if engine == "ort-noopt":
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        dtype = np.uint8 if session.get_inputs()[0].type == "tensor(uint8)" else np.float32

        def predict(x):
            return session.run(None, {"images": x})[0]

        compile_for = None
    else:
        import openvino as ov  # noqa: PLC0415

        core = ov.Core()
        config = {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY",
                  "INFERENCE_PRECISION_HINT": "f32"}  # fmt: skip
        compiled = {}
        kind = core.read_model(str(path)).inputs[0].element_type.get_type_name()
        dtype = np.uint8 if kind == "u8" else np.float32

        def compile_for(b):
            if b not in compiled:
                model = core.read_model(str(path))
                model.reshape({"images": [b, 3, 96, 128]})  # a fixed shape per batch size
                compiled[b] = core.compile_model(model, "CPU", config).create_infer_request()
            return compiled[b]

        def predict(x):
            request = compile_for(len(x))
            return request.infer({0: x})[0]

        compile_for(1)
    return predict, compile_for, time.perf_counter() - started, dtype


def child(args: argparse.Namespace) -> None:
    """Measure ONE variant; print one JSON line; save its validation logits."""
    from bench import latency_profile  # noqa: PLC0415 (your kata P11.8)

    engine, file, _ = VARIANTS[args.child]
    path = args.models / file if file else None
    images = np.load(args.results / "val_images.npy")
    predict, compile_for, load_s, dtype = make_runner(engine, path, args.weights, args.threads)
    images = images.astype(dtype)
    if compile_for is not None:
        for b in BATCHES:
            compile_for(b)
    inputs = {b: np.ascontiguousarray(images[:b]) for b in BATCHES}
    profile = latency_profile(lambda b: predict(inputs[b]), BATCHES,
                              warmup=args.warmup, iters=args.iters)  # fmt: skip
    chunks = []
    for start in range(0, len(images), 32):  # the last batch is padded to 32 for OpenVINO
        x = images[start : start + 32]
        padded = np.concatenate([x, images[: 32 - len(x)]]) if len(x) < 32 else x
        chunks.append(predict(np.ascontiguousarray(padded))[: len(x)])
    np.save(args.results / f"logits_{args.child}.npy", np.concatenate(chunks))
    print(json.dumps({"load_s": load_s, "profile": {str(b): s for b, s in profile.items()}}))


def run_child(name: str, args: argparse.Namespace) -> tuple[dict, float]:
    """Start a child for one variant; return its JSON result and its peak memory (MB)."""
    command = [sys.executable, str(HERE / "bench_cpu.py"), "--child", name,
               "--models", str(args.models), "--results", str(args.results),
               "--threads", str(args.threads), "--iters", str(args.iters),
               "--warmup", str(args.warmup)]  # fmt: skip
    if args.weights:
        command += ["--weights", str(args.weights)]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    out, err = process.communicate()
    if process.returncode != 0:
        raise RuntimeError(f"{name} failed:\n{err[-2000:]}")
    lines = [line for line in out.splitlines() if line.startswith("{")]
    return json.loads(lines[-1]), _peak_mb(err)


def _peak_mb(stderr: str) -> float:
    for line in stderr.splitlines():
        if line.startswith("PEAK_RSS_KB "):
            return int(line.split()[1]) / 1024
    return float("nan")


def size_mb(name: str, args: argparse.Namespace) -> float:
    engine, file, _ = VARIANTS[name]
    if file is None:
        return args.weights.stat().st_size / 1e6
    return (args.models / file).stat().st_size / 1e6


def main() -> None:
    parser = argparse.ArgumentParser(description="Latency, accuracy, size and memory on CPU")
    parser.add_argument("--weights", type=Path, help="best.pt of PJ2 (for torch-fp32)")
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--cache", type=Path, default=Path("/data/trivision/cache_128x96.pt"))
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--only", help="comma-separated names (see --list)")
    parser.add_argument("--reference", default="torch-fp32", help="variant to compare with")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    parser.add_argument("--prepare", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.prepare:
        prepare_inputs(args.cache, args.results)
        return
    if args.list:
        for name, (_, file, what) in VARIANTS.items():
            print(f"{name:16} {file or 'best.pt':26} {what}")
        return
    if args.child:
        try:
            child(args)
        finally:
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # kB on Linux
            print(f"PEAK_RSS_KB {peak}", file=sys.stderr)
        return

    parent(args)


def parent(args: argparse.Namespace) -> None:
    """Run one child per variant, then compare their logits, print and save the table.

    The parent imports neither torch nor a runtime before the children have run: on Linux,
    a child started by a big process inherits its memory peak (``ru_maxrss``).
    """
    names = args.only.split(",") if args.only else list(VARIANTS)
    unknown = [n for n in names + [args.reference] if n not in VARIANTS]
    if unknown:
        sys.exit(f"unknown variant(s) {unknown}; python bench_cpu.py --list shows them")
    missing = [n for n in names if VARIANTS[n][1] and not (args.models / VARIANTS[n][1]).exists()]
    for name in missing:  # not built yet: say so rather than leave a silent hole in the table
        print(f"  skipped {name}: {args.models / VARIANTS[name][1]} not found (see the lab)")
    names = [n for n in names if n not in missing]
    names = [args.reference] + [n for n in names if n != args.reference]  # the reference first
    if "torch-fp32" in names and args.weights is None:
        sys.exit("torch-fp32 needs --weights (your best.pt of PJ2), or --reference ort-fp32")
    subprocess.run([sys.executable, str(HERE / "bench_cpu.py"), "--prepare", "--cache",
                    str(args.cache), "--results", str(args.results)], check=True)  # fmt: skip
    labels = np.load(args.results / "val_labels.npy")
    print(f"{len(labels)} validation images; {args.threads} threads; batches {BATCHES}; "
          f"{args.iters} timed calls after {args.warmup} warm-up calls")  # fmt: skip
    measured = {}
    for name in names:
        started = time.perf_counter()
        measured[name] = run_child(name, args)
        print(f"  {name}: measured in {time.perf_counter() - started:.0f} s", flush=True)

    from parity import compare_outputs  # noqa: PLC0415 (your kata P11.10; imports torch)

    rows, reference = [], None  # the logits of the reference variant, measured first
    header = ("| variant | b=1 p50 ms | b=1 p99 ms | b=32 img/s | accuracy | agreement | "
              "max abs | MB | load s | peak RSS MB |")  # fmt: skip
    table = [header, "|" + "---|" * 10]
    for name, (result, peak) in measured.items():
        logits = np.load(args.results / f"logits_{name}.npy")
        if reference is None:
            reference = logits  # --reference (torch-fp32 by default): agreement and max abs
        parity = compare_outputs(reference, logits)
        p1, p32 = result["profile"]["1"], result["profile"]["32"]
        row = {
            "variant": name,
            "b1_p50_ms": p1["p50_ms"],
            "b1_p95_ms": p1["p95_ms"],
            "b1_p99_ms": p1["p99_ms"],
            "b8_p50_ms": result["profile"]["8"]["p50_ms"],
            "b32_p50_ms": p32["p50_ms"],
            "b32_img_s": p32["images_per_s"],
            "accuracy": float((logits.argmax(1) == labels).mean()),
            "agreement": parity["agreement"],
            "max_abs": parity["max_abs"],
            "size_mb": size_mb(name, args),
            "load_s": result["load_s"],
            "peak_rss_mb": peak,
        }
        rows.append(row)
        table.append(f"| {name} | {row['b1_p50_ms']:.2f} | {row['b1_p99_ms']:.2f} | "
                     f"{row['b32_img_s']:.0f} | {row['accuracy']:.3f} | {row['agreement']:.3f} | "
                     f"{row['max_abs']:.2g} | {row['size_mb']:.1f} | {row['load_s']:.2f} | "
                     f"{row['peak_rss_mb']:.0f} |")  # fmt: skip
    print("\n".join(table))
    with open(args.results / "bench.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.results / "bench.md").write_text("\n".join(table) + "\n")
    print(f"saved {args.results / 'bench.csv'} and {args.results / 'bench.md'}")


if __name__ == "__main__":
    main()
