"""Train TriVision's small CNN with Keras 3, on the backend of your choice (P13 lab, steps C and D).

    python train.py --backend torch              # PyTorch computes
    python train.py --backend jax                # JAX computes (XLA)
    python train.py --backend tensorflow         # TensorFlow computes

The same code, the same data pipeline (YOUR kata P13.9), three computing engines. The run
writes runs/<backend>/: best.keras (the best epoch on validation), history.csv (one line
per epoch) and summary.json (the numbers of the 📏 table).
"""

import argparse
import json
import os
import statistics
import sys
import time

parser = argparse.ArgumentParser(description="P13 lab: train TriVision with Keras 3")
parser.add_argument("--backend", choices=["torch", "jax", "tensorflow"], required=True)
parser.add_argument("--epochs", type=int, default=20)
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

# The backend is read when Keras is FIRST imported: set it before any import of Keras.
os.environ["KERAS_BACKEND"] = args.backend
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # fewer TensorFlow log lines (not all)

import keras  # noqa: E402
import numpy as np  # noqa: E402
import trivision_keras as tk  # noqa: E402
from keras import layers  # noqa: E402

try:
    from pipeline import make_dataset  # noqa: E402  (YOUR kata P13.9)
except ImportError:
    sys.exit("katas/pipeline.py not found: run python tools/start_module.py P13 first")


class EpochTimer(keras.callbacks.Callback):
    """A callback: Keras calls its methods at given moments of fit (here, around each epoch)."""

    def __init__(self) -> None:
        super().__init__()
        self.seconds: list[float] = []

    def on_epoch_begin(self, epoch, logs=None) -> None:
        self.started = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None) -> None:
        self.seconds.append(time.perf_counter() - self.started)


def latency_ms(call, x, repeats: int = 100) -> float:
    """Median duration of call(x), in milliseconds, after 5 warm-up calls."""
    for _ in range(5):
        call(x)
    durations = []
    for _ in range(repeats):
        started = time.perf_counter()
        call(x)
        durations.append((time.perf_counter() - started) * 1000)
    return statistics.median(durations)


def main() -> None:
    keras.utils.set_random_seed(args.seed)  # Python, NumPy and the backend's generator
    out = tk.HERE / "runs" / args.backend
    out.mkdir(parents=True, exist_ok=True)

    x_train, y_train = tk.load_split("train")
    x_val, y_val = tk.load_split("val")
    train_ds = make_dataset(
        x_train, y_train, batch_size=args.batch_size, training=True, seed=args.seed
    )
    val_ds = make_dataset(x_val, y_val, batch_size=128, training=False)

    normalizer = layers.Normalization(axis=-1, name="normalize")
    normalizer.adapt(tk.to_keras_images(x_train))  # mean and variance of each channel
    model = tk.build_model(normalizer)
    steps = args.epochs * (len(x_train) // args.batch_size)  # optimizer steps of the whole run
    schedule = keras.optimizers.schedules.CosineDecay(args.lr, decay_steps=steps)
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=schedule),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    print(f"backend {keras.backend.backend()}, Keras {keras.__version__}, "
          f"{model.count_params():,} parameters")  # fmt: skip

    timer = EpochTimer()
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            out / "best.keras", monitor="val_accuracy", save_best_only=True
        ),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        keras.callbacks.CSVLogger(out / "history.csv"),
        timer,
    ]
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        shuffle=False,  # your pipeline already shuffles (kata P13.9): fit cannot shuffle a tf.data
        verbose=2,  # one line per epoch
    )

    best = keras.saving.load_model(out / "best.keras", compile=False)
    logits = keras.ops.convert_to_numpy(best.predict(tk.to_keras_images(x_val), verbose=0))
    accuracy = float(np.mean(logits.argmax(axis=1) == y_val))
    one = tk.to_keras_images(x_val[:1])
    summary = {
        "backend": args.backend,
        "epochs_run": len(timer.seconds),
        "first_epoch_s": round(timer.seconds[0], 2),
        "median_epoch_s": round(statistics.median(timer.seconds[1:]), 2),
        "best_val_accuracy": round(accuracy, 4),
        "best_epoch": int(np.argmax(history.history["val_accuracy"])) + 1,
        "call_1_image_ms": round(latency_ms(lambda x: best(x, training=False), one), 2),
        "predict_on_batch_1_image_ms": round(latency_ms(best.predict_on_batch, one), 2),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
