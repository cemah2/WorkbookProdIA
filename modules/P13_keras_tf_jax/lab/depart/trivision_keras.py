"""TriVision in Keras 3: the model shared by the lab's scripts (P13 lab, step B).

Keras reads its backend ONCE, when it is first imported: a script sets the environment
variable KERAS_BACKEND (``torch``, ``jax`` or ``tensorflow``) BEFORE importing this module.

    import os; os.environ["KERAS_BACKEND"] = "jax"
    import trivision_keras
"""

import keras
from keras import layers
from trivision_data import CLASSES, DATA, HERE, load_split, to_keras_images

__all__ = ["CLASSES", "DATA", "HERE", "INPUT_SHAPE", "build_model", "load_split", "to_keras_images"]
INPUT_SHAPE = (48, 64, 3)  # height, width, channels: Keras puts the channels last


def build_model(normalizer: layers.Normalization, num_classes: int = len(CLASSES)) -> keras.Model:
    """A small CNN for TriVision, written with the functional API of Keras.

    ``normalizer`` is a ``Normalization`` layer already ``adapt``-ed to the training images
    (it subtracts their mean and divides by their standard deviation, channel by channel):
    the normalization travels inside the model, and the exported model receives raw
    pixels in [0, 1]. ``RandomFlip`` is meant for training (``fit``): outside ``fit``, call
    the model with ``training=False``, or the flip stays active (P13 §2); the default
    SavedModel export keeps it active too (lab, step F).
    """
    inputs = keras.Input(shape=INPUT_SHAPE, name="image")
    x = layers.RandomFlip("horizontal", name="flip")(inputs)
    x = normalizer(x)
    for i, filters in enumerate((32, 64, 128), start=1):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"conv{i}")(x)
        x = layers.BatchNormalization(name=f"bn{i}")(x)
        x = layers.ReLU(name=f"relu{i}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="dropout")(x)
    outputs = layers.Dense(num_classes, name="logits")(x)  # logits: no softmax here
    return keras.Model(inputs, outputs, name="trivision_cnn")


if __name__ == "__main__":
    # python trivision_keras.py: the model's layers, output shapes and parameter counts.
    placeholder = layers.Normalization(
        mean=[0.0, 0.0, 0.0], variance=[1.0, 1.0, 1.0], name="normalize"
    )
    build_model(placeholder).summary()
