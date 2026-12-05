"""Export TriVision for production and the edge: SavedModel and LiteRT (P13 lab, step F).

    python export.py runs/jax/best.keras

Loads the .keras file with the TensorFlow backend (whatever backend trained it), then writes
in export/:
- trivision_savedmodel_default/ : a TensorFlow SavedModel made by model.export() as it is;
- trivision_savedmodel/ : the same, with an explicit inference endpoint (training=False);
- trivision_fp32.tflite : LiteRT, float32 weights;
- trivision_int8_dynamic.tflite : LiteRT, weights stored in int8 (no calibration data);
- trivision_int8_static.tflite : LiteRT, weights AND activations in int8, calibrated on 200
  training images (the inputs and outputs stay float32);
- keras_val_logits.npy : the Keras logits of the validation images, the reference for
  litert_bench.py.
"""

import argparse
import os
from pathlib import Path

os.environ["KERAS_BACKEND"] = "tensorflow"  # export needs TensorFlow's converters
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
import trivision_keras as tk  # noqa: E402


def representative_images(count: int = 200):
    """Calibration data for static int8: a generator of single training images."""
    x_train, _ = tk.load_split("train")
    images = tk.to_keras_images(x_train[np.random.default_rng(0).permutation(len(x_train))[:count]])

    def generator():
        for image in images:
            yield [image[None]]  # a list with one input of batch 1

    return generator


def main() -> None:
    parser = argparse.ArgumentParser(description="P13 lab: SavedModel and LiteRT export")
    parser.add_argument("model", type=Path, help="a .keras file, e.g. runs/jax/best.keras")
    parser.add_argument("--out", type=Path, default=tk.HERE / "export")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    model = keras.saving.load_model(args.model, compile=False)
    x_val, _ = tk.load_split("val")
    np.save(args.out / "keras_val_logits.npy", model.predict(tk.to_keras_images(x_val), verbose=0))

    # 1. The SavedModel that model.export() makes by default...
    default = args.out / "trivision_savedmodel_default"
    model.export(default, format="tf_saved_model", verbose=False)
    # 2. ...and one whose "serve" endpoint calls the model in inference mode, explicitly.
    saved = args.out / "trivision_savedmodel"
    archive = keras.export.ExportArchive()
    archive.track(model)  # the variables (weights) to save with the graph
    archive.add_endpoint(
        name="serve",
        fn=lambda images: model(images, training=False),
        input_signature=[keras.InputSpec(shape=(None, *tk.INPUT_SHAPE), dtype="float32")],
    )
    archive.write_out(str(saved), verbose=False)
    variants = {
        "trivision_fp32.tflite": {},
        "trivision_int8_dynamic.tflite": {"optimizations": [tf.lite.Optimize.DEFAULT]},
        "trivision_int8_static.tflite": {
            "optimizations": [tf.lite.Optimize.DEFAULT],
            "representative_dataset": representative_images(),
        },
    }
    for name, options in variants.items():
        model.export(args.out / name, format="litert", verbose=False, **options)

    # A SavedModel reloads WITHOUT Keras: call it twice on the same 64 images, compare.
    reference = np.load(args.out / "keras_val_logits.npy")[:64]
    images = tf.constant(tk.to_keras_images(x_val[:64]))
    for path in (default, saved):
        reloaded = tf.saved_model.load(str(path))
        first, second = reloaded.serve(images).numpy(), reloaded.serve(images).numpy()
        print(f"{path.name}: max |logits - Keras logits| = {np.abs(first - reference).max():.2e}, "
              f"between two calls = {np.abs(first - second).max():.2e}")  # fmt: skip

    size = sum(f.stat().st_size for f in saved.rglob("*") if f.is_file())
    print(f"{saved.name + '/':<30} {size / 1e3:8.1f} kB (graph + weights)")
    for name in variants:
        print(f"{name:<30} {(args.out / name).stat().st_size / 1e3:8.1f} kB")


if __name__ == "__main__":
    main()
