"""Measure a model folder the way a pod runs it: one fresh process, N threads (J2).

    uv run python -m trivision_serve.bench artifacts/int8 --threads 2

The measuring process imports NumPy and ONNX Runtime only (no PyTorch, unlike the shell
that exported the model), so that its peak memory is the model's. It reports:
- ``load_s``: the time to create the ONNX Runtime session (a pod's start-up cost);
- ``p50_ms``, ``p95_ms``, ``p99_ms``, ``mean_ms``: the latency of ONE image (batch 1, what
  the camera sends), over ``--iters`` calls after 20 warm-up calls (``np.percentile``,
  linear method, as in P11);
- ``batch32_img_s``: the throughput with batches of 32 images (for comparison only: the API
  serves one image per request);
- ``accuracy`` on the validation images, and ``peak_rss_mb``, the largest resident memory of
  the process (``ru_maxrss``), ``size_mb`` the size of model.onnx;
- ``machine``: the processor and its number of logical CPUs: a measure without its machine
  means nothing.
The release gate (release.py) calls it once per model, in a child process.
"""

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

WARMUP = 20


def machine() -> str:
    """The processor's name and the number of logical CPUs this process may use."""
    name = platform.processor() or "unknown CPU"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                name = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return f"{name}, {len(os.sched_getaffinity(0))} logical CPUs, {platform.node()}"


def measure(
    folder: Path, threads: int, images: np.ndarray, labels: np.ndarray, iters: int = 1000
) -> tuple[dict, np.ndarray]:
    """Measure ``folder/model.onnx`` in THIS process: ``(measures, logits of every image)``."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    started = time.perf_counter()
    session = ort.InferenceSession(
        str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"]
    )
    load_s = time.perf_counter() - started
    name = session.get_inputs()[0].name

    for i in range(WARMUP):
        session.run(None, {name: images[i % len(images)][None]})
    latencies = []
    for i in range(iters):
        x = images[i % len(images)][None]
        started = time.perf_counter()
        session.run(None, {name: x})
        latencies.append((time.perf_counter() - started) * 1000)
    ms = np.asarray(latencies)

    batch = images[:32]
    session.run(None, {name: batch})
    started = time.perf_counter()
    for _ in range(5):
        session.run(None, {name: batch})
    batch32 = 5 * len(batch) / (time.perf_counter() - started)

    logits = np.concatenate(
        [session.run(None, {name: images[i : i + 32]})[0] for i in range(0, len(images), 32)]
    )
    measures = {
        "threads": threads,
        "iters": iters,
        "load_s": round(load_s, 3),
        "p50_ms": round(float(np.percentile(ms, 50)), 3),
        "p95_ms": round(float(np.percentile(ms, 95)), 3),
        "p99_ms": round(float(np.percentile(ms, 99)), 3),
        "mean_ms": round(float(ms.mean()), 3),
        "batch32_img_s": round(batch32, 1),
        "accuracy": round(float((logits.argmax(1) == labels).mean()), 4),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "size_mb": round((folder / "model.onnx").stat().st_size / 1e6, 2),
        "machine": machine(),
    }
    return measures, logits


def measure_in_child(
    folder: Path, threads: int, data: Path, logits_out: Path, iters: int = 1000
) -> dict:
    """Run ``measure`` in a fresh Python process (its own memory peak); return its measures
    and leave the logits of the validation images in ``logits_out`` (.npy)."""
    command = [sys.executable, "-m", "trivision_serve.bench", str(folder), "--threads",
               str(threads), "--data", str(data), "--iters", str(iters),
               "--logits", str(logits_out), "--json"]  # fmt: skip
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"measuring {folder} failed:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout)


def main() -> None:
    parser = argparse.ArgumentParser(description="Latency, accuracy and memory of a model folder")
    parser.add_argument("folder", type=Path, help="a model folder holding model.onnx")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--iters", type=int, default=1000)
    parser.add_argument("--logits", type=Path, help="save the validation logits here (.npy)")
    parser.add_argument("--json", action="store_true", help="print the measures as JSON")
    args = parser.parse_args()
    with np.load(args.data / "val.npz") as data:
        images, labels = data["images"], data["labels"]
    measures, logits = measure(args.folder, args.threads, images, labels, args.iters)
    if args.logits:
        np.save(args.logits, logits)
    if args.json:
        print(json.dumps(measures))
        return
    for key, value in measures.items():
        print(f"{key:14} {value}")


if __name__ == "__main__":
    main()
