"""Run the LiteRT files like a small device would: one image at a time (P13 lab, step F).

    python litert_bench.py export/*.tflite

For each file: its size, the accuracy on the 378 validation images, the agreement with the
Keras model (same predicted class) and the largest gap between logits, and the median
latency of one image. Only NumPy and the LiteRT runtime (ai_edge_litert): what a device
needs, without TensorFlow, Keras or PyTorch.
"""

import argparse
import statistics
import time
from pathlib import Path

import numpy as np
import trivision_data as data
from ai_edge_litert.interpreter import Interpreter


def main() -> None:
    parser = argparse.ArgumentParser(description="P13 lab: LiteRT benchmark")
    parser.add_argument("files", type=Path, nargs="+", help=".tflite files")
    parser.add_argument("--threads", type=int, default=2, help="CPU threads of the runtime")
    args = parser.parse_args()

    x_val, y_val = data.load_split("val")
    images = data.to_keras_images(x_val)
    reference = np.load(args.files[0].parent / "keras_val_logits.npy")
    print(f"{len(images)} validation images, one at a time, {args.threads} threads")
    print("file                          |  size kB | accuracy | same class as Keras | "
          "max |logits gap| | ms per image")  # fmt: skip
    for path in args.files:
        interpreter = Interpreter(model_path=str(path), num_threads=args.threads)
        run = interpreter.get_signature_runner("serving_default")  # the model's entry point
        logits = np.concatenate([run(image=image[None])["output_0"] for image in images])
        durations = []
        for image in images[:200]:
            started = time.perf_counter()
            run(image=image[None])
            durations.append((time.perf_counter() - started) * 1000)
        accuracy = np.mean(logits.argmax(1) == y_val)
        same = int(np.sum(logits.argmax(1) == reference.argmax(1)))
        gap = np.abs(logits - reference).max()
        median = statistics.median(durations)
        print(f"{path.name:<29} | {path.stat().st_size / 1e3:8.1f} | {accuracy:8.4f} | "
              f"{same:>13}/{len(images)} | {gap:16.2e} | {median:12.3f}")  # fmt: skip


if __name__ == "__main__":
    main()
