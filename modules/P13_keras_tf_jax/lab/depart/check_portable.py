"""One .keras file, three backends: the same predictions? (P13 lab, step E).

    python check_portable.py runs/jax/best.keras

A Python process can only use ONE Keras backend (the one set before Keras is imported):
this script starts one child process per backend. Each child loads the file, computes the
logits of the 378 validation images and writes them to a temporary file; the parent
compares them with those of the first backend.
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

BACKENDS = ("jax", "torch", "tensorflow")


def child(backend: str, model_path: str, out: str) -> None:
    """Runs in a child process: load the model with ``backend``, save the val logits."""
    os.environ["KERAS_BACKEND"] = backend
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import keras  # noqa: PLC0415  (imported here, after choosing the backend)
    import trivision_keras as tk  # noqa: PLC0415

    model = keras.saving.load_model(model_path, compile=False)  # weights + architecture only
    x_val, _ = tk.load_split("val")
    logits = model.predict(tk.to_keras_images(x_val), batch_size=128, verbose=0)
    np.save(out, keras.ops.convert_to_numpy(logits))


def main() -> None:
    parser = argparse.ArgumentParser(description="P13 lab: the same model on three backends")
    parser.add_argument("model", type=Path, help="a .keras file, e.g. runs/jax/best.keras")
    parser.add_argument("--child", nargs=2, metavar=("BACKEND", "OUT"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        child(args.child[0], str(args.model), args.child[1])
        return

    import trivision_data as data  # noqa: PLC0415  (no Keras in the parent process)

    _, y_val = data.load_split("val")
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for backend in BACKENDS:
            out = Path(tmp) / f"{backend}.npy"
            command = [sys.executable, __file__, str(args.model), "--child", backend, str(out)]
            subprocess.run(command, check=True, capture_output=True)
            results[backend] = np.load(out)

    first = BACKENDS[0]
    print(f"model {args.model}: {len(y_val)} validation images, compared with {first}")
    print("backend     | accuracy | max |logits - " + first + " logits| | same class")
    for backend, logits in results.items():
        accuracy = np.mean(logits.argmax(1) == y_val)
        gap = np.abs(logits - results[first]).max()
        same = int(np.sum(logits.argmax(1) == results[first].argmax(1)))
        print(f"{backend:<11} | {accuracy:8.4f} | {gap:24.2e} | {same}/{len(y_val)}")


if __name__ == "__main__":
    main()
