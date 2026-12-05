"""TriVision in Python: the twin of trivision_infer.cpp (P14 lab, steps F and H).

    python infer.py --model models/teacher.onnx --threads 1                  # NumPy, blocks
    python infer.py --model models/teacher.onnx --resize pillow               # as in PJ2
    python infer.py --model models/teacher.onnx --preprocess cpp              # your C++ (fastprep)

Same frames, same steps, same measures as the C++ program: read one frame, shrink it by 4
(--resize box: mean of each 4 x 4 block, like your kata P14.6; --resize pillow: Pillow's
bilinear resizing, the one that made PJ2's training images), run the model with ONNX
Runtime, take the largest logit. Writes the logits to a CSV file, prints the accuracy and
the latencies (nearest-rank percentiles, as in the C++ program).
"""

import time

STARTED = time.perf_counter()  # before the heavy imports: they are part of the start-up

import argparse  # noqa: E402
import csv  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from PIL import Image  # noqa: E402


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile, the same definition as trivision_infer.cpp."""
    ordered = sorted(values)
    return ordered[max(math.ceil(q / 100 * len(ordered) - 1e-6), 1) - 1]


def box_numpy(frame: np.ndarray, factor: int) -> np.ndarray:
    """(H, W, 3) uint8 -> (3, H/f, W/f) uint8: mean of each block, halves rounded up."""
    height, width, _ = frame.shape
    blocks = frame.reshape(height // factor, factor, width // factor, factor, 3)
    area = factor * factor
    sums = blocks.sum(axis=(1, 3), dtype=np.int32)
    return ((sums + area // 2) // area).astype(np.uint8).transpose(2, 0, 1)


def make_preprocess(resize: str, engine: str, factor: int):
    if resize == "pillow":

        def pillow(frame: np.ndarray) -> np.ndarray:
            size = (frame.shape[1] // factor, frame.shape[0] // factor)
            small = Image.fromarray(frame).resize(size, Image.Resampling.BILINEAR)
            return np.asarray(small).transpose(2, 0, 1)

        return pillow
    if engine == "cpp":
        sys.path.insert(0, str(Path(__file__).resolve().parent / "build"))
        import fastprep  # noqa: PLC0415 (built by CMake from YOUR katas/preprocess.hpp)

        return lambda frame: fastprep.box_downscale(frame, factor)
    return lambda frame: box_numpy(frame, factor)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--frames", default="data/frames")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--resize", choices=["box", "pillow"], default="box")
    parser.add_argument("--preprocess", choices=["numpy", "cpp"], default="numpy")
    parser.add_argument("--factor", type=int, default=4)
    parser.add_argument("--out", default=None, help="default: results/predictions_py_<variant>.csv")
    return parser.parse_args()


def open_session(model: str, threads: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])


def stream(args, session, preprocess, count: int, height: int, width: int, labels: list[int]):
    """Every frame, one at a time: (latencies per stage, CSV rows, correct predictions)."""
    input_name = session.get_inputs()[0].name
    frame = np.empty((height, width, 3), dtype=np.uint8)  # reused for every frame
    times: dict[str, list[float]] = {"preprocess": [], "inference ": [], "total     ": []}
    rows, correct = [], 0
    with open(f"{args.frames}.u8", "rb") as pixels:
        pixels.readinto(memoryview(frame).cast("B"))
        session.run(None, {input_name: preprocess(frame)[None]})  # warm-up
        pixels.seek(0)
        for i in range(count):
            pixels.readinto(memoryview(frame).cast("B"))
            t0 = time.perf_counter()
            chw = preprocess(frame)
            t1 = time.perf_counter()
            logits = session.run(None, {input_name: chw[None]})[0][0]
            best = int(np.argmax(logits))
            t2 = time.perf_counter()
            times["preprocess"].append((t1 - t0) * 1000)
            times["inference "].append((t2 - t1) * 1000)
            times["total     "].append((t2 - t0) * 1000)
            correct += best == labels[i]
            rows.append([i, labels[i], best, *(f"{v:.9g}" for v in logits)])
    return times, rows, correct


def main() -> None:
    args = parse_args()
    variant = "pillow" if args.resize == "pillow" else f"box_{args.preprocess}"
    out = Path(args.out or f"results/predictions_py_{variant}.csv")
    meta = Path(f"{args.frames}.txt").read_text().split()
    count, height, width = map(int, meta[:3])
    labels = [int(v) for v in meta[3 : 3 + count]]
    preprocess = make_preprocess(args.resize, args.preprocess, args.factor)
    session = open_session(args.model, args.threads)
    ready_s = time.perf_counter() - STARTED
    times, rows, correct = stream(args, session, preprocess, count, height, width, labels)

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "label", "predicted"] + [f"logit{k}" for k in range(6)])
        writer.writerows(rows)

    label = f"{args.resize}, {'C++ (fastprep)' if variant == 'box_cpp' else 'Python'}"
    print(
        f"model {args.model}, {args.threads} thread(s), {count} frames {width}x{height} -> "
        f"{width // args.factor}x{height // args.factor} ({label})"
    )
    print(f"ready after {ready_s:.3f} s (imports and model loaded)")
    print(f"accuracy {correct / count:.3f} ({correct}/{count})")
    for name, values in times.items():
        print(f"{name}  p50 {percentile(values, 50):.3f} ms  p95 {percentile(values, 95):.3f} ms")
    print(f"predictions: {out}")


if __name__ == "__main__":
    main()
