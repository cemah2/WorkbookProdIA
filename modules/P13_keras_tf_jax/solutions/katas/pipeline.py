"""P13 · A tf.data input pipeline for TriVision's images (P13.9).

``tf.data`` is TensorFlow's way of feeding a model: a ``Dataset`` is a recipe (read,
transform, shuffle, group into batches, prepare the next batch in advance) that runs in
C++, in parallel, while the model computes. Keras 3 accepts a ``tf.data.Dataset`` in
``fit`` whatever the backend (JAX, PyTorch or TensorFlow): the lab trains TriVision with
your pipeline.

The images arrive as the caches of P08 store them: uint8, PyTorch layout (N, 3, H, W).
Keras wants floats, channels last (N, H, W, 3).

Run the tests:
    python -m pytest modules/P13_keras_tf_jax/tests/test_pipeline.py -q
"""

import numpy as np
import tensorflow as tf


def make_dataset(
    images: np.ndarray, labels: np.ndarray, *, batch_size: int, training: bool, seed: int = 0
) -> tf.data.Dataset:
    """A ``tf.data.Dataset`` of batches ``(x, y)`` from images and labels in memory.

    Inputs: ``images`` uint8 (N, 3, H, W); ``labels`` integers (N,).
    Each element is a batch: ``x`` float32 (B, H, W, 3), the pixels divided by 255 (values
    in [0, 1]), channels last; ``y`` int32 (B,).

    - ``training=True``: the order of the examples is shuffled over the WHOLE set (a
      shuffle buffer of N), with ``seed``, and differently at each epoch (each new
      iteration over the dataset); the last incomplete batch is dropped, so every batch
      has exactly ``batch_size`` examples. Two datasets built with the same seed give the
      same order.
    - ``training=False``: the order is kept, and the last batch may be smaller.

    Build it from the arrays as they are (``from_tensor_slices``), and convert inside the
    pipeline (``map``, with ``num_parallel_calls=tf.data.AUTOTUNE``): the uint8 images take
    4 times less memory than floats. Shuffle before batching, and end with
    ``prefetch(tf.data.AUTOTUNE)``, which prepares the next batch while the model computes.

    Raises ValueError if ``images`` is not (N, 3, H, W), if ``labels`` does not have N
    values, or if ``batch_size`` < 1.
    """
    images, labels = np.asarray(images), np.asarray(labels)
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"expected images (N, 3, H, W), got shape {images.shape}")
    if labels.shape != (len(images),):
        raise ValueError(f"expected {len(images)} labels, got shape {labels.shape}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")

    def to_float_channels_last(image: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image = tf.transpose(tf.cast(image, tf.float32) / 255.0, perm=(1, 2, 0))  # (H, W, 3)
        return image, tf.cast(label, tf.int32)

    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        dataset = dataset.shuffle(len(images), seed=seed, reshuffle_each_iteration=True)
    dataset = dataset.map(to_float_channels_last, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size, drop_remainder=training)
    return dataset.prefetch(tf.data.AUTOTUNE)
