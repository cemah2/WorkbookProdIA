"""P13 · Port a PyTorch model to Keras 3, with the same weights and the same outputs (P13.6).

You often receive a model in one framework and need it in another: a PyTorch checkpoint
to serve on a phone through Keras and LiteRT, a Keras model to read in a PyTorch code
base. Both networks below compute the same function; only the way they store their
weights and their images differs. Copy the weights of the trained PyTorch network into
the Keras one, so that both give the same logits for the same images.

Run the tests (the Keras backend is JAX by default, set KERAS_BACKEND to try another):
    python -m pytest modules/P13_keras_tf_jax/tests/test_port.py -q
"""

import keras
import numpy as np
import torch
from keras import layers
from torch import nn


class TorchNet(nn.Module):
    """Provided: a small CNN for images (N, 3, height, width), PyTorch layout.

    conv1 (3 -> 8, 3x3, no bias) -> bn1 -> ReLU -> max pool 2
    conv2 (8 -> 16, 3x3) -> ReLU -> max pool 2 -> flatten -> fc1 (32) -> ReLU -> fc2 (logits)
    """

    def __init__(self, num_classes: int = 6, height: int = 12, width: int = 16) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(8)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(16 * (height // 4) * (width // 4), 32)
        self.fc2 = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(torch.relu(self.bn1(self.conv1(x))))
        x = self.pool(torch.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        return self.fc2(torch.relu(self.fc1(x)))


def build_keras_net(num_classes: int = 6, height: int = 12, width: int = 16) -> keras.Model:
    """Provided: the same network in Keras 3, for images (N, height, width, 3).

    Same layers, same names (``conv1``, ``bn1``, ``conv2``, ``fc1``, ``fc2``), and the
    batch normalization set like PyTorch's defaults (``epsilon=1e-5``; Keras' ``momentum``
    is 1 minus PyTorch's). Its weights are random until you copy the PyTorch ones.
    """
    inputs = keras.Input(shape=(height, width, 3), name="image")
    x = layers.Conv2D(8, 3, padding="same", use_bias=False, name="conv1")(inputs)
    x = layers.BatchNormalization(epsilon=1e-5, momentum=0.9, name="bn1")(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(16, 3, padding="same", name="conv2")(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(32, activation="relu", name="fc1")(x)
    outputs = layers.Dense(num_classes, name="fc2")(x)
    return keras.Model(inputs, outputs, name="keras_net")


def to_channels_last(images: np.ndarray) -> np.ndarray:
    """Images (N, C, H, W) of PyTorch -> the same images (N, H, W, C) for Keras.

    Returns a new contiguous array, same dtype; the input is not modified. Moving the
    channel axis is a transposition: a ``reshape`` would keep the numbers in the same
    order and mix the pixels.

    Raises ValueError if ``images`` is not 4-D.

    >>> to_channels_last(np.zeros((2, 3, 12, 16))).shape
    (2, 12, 16, 3)
    """
    images = np.asarray(images)
    if images.ndim != 4:
        raise ValueError(f"expected images (N, C, H, W), got shape {images.shape}")
    return np.ascontiguousarray(images.transpose(0, 2, 3, 1))


def copy_torch_to_keras(torch_model: TorchNet, keras_model: keras.Model) -> None:
    """Copy every weight of ``torch_model`` into ``keras_model`` (built by build_keras_net).

    After the copy, for any images ``x`` (N, 3, H, W) and the PyTorch network in eval mode:
        keras_model(to_channels_last(x), training=False)  ==  torch_model(x)
    (to about 1e-5). Write the weights with ``layer.set_weights([...])`` (NumPy arrays, in
    the order of ``layer.get_weights()``); do not modify ``torch_model``.

    What differs between the two frameworks (P13 §5):
    - a convolution kernel is (out, in, kh, kw) in PyTorch, (kh, kw, in, out) in Keras;
    - a dense kernel is (out, in) in PyTorch, (in, out) in Keras;
    - batch normalization: Keras keeps [gamma, beta, moving_mean, moving_variance],
      PyTorch ``weight``, ``bias``, ``running_mean``, ``running_var`` (and
      ``num_batches_tracked``, which Keras does not need);
    - flatten: PyTorch flattens a feature map (C, H, W) in that order, Keras flattens
      (H, W, C): the rows of fc1's kernel must follow Keras' order.

    Nothing is returned: ``keras_model`` is changed in place.
    """
    state = {
        name: tensor.detach().cpu().numpy() for name, tensor in torch_model.state_dict().items()
    }

    # Convolutions: (out, in, kh, kw) -> (kh, kw, in, out).
    keras_model.get_layer("conv1").set_weights([state["conv1.weight"].transpose(2, 3, 1, 0)])
    keras_model.get_layer("conv2").set_weights(
        [state["conv2.weight"].transpose(2, 3, 1, 0), state["conv2.bias"]]
    )

    # Batch normalization: same four vectors, other names, other order of storage.
    keras_model.get_layer("bn1").set_weights(
        [
            state["bn1.weight"],
            state["bn1.bias"],
            state["bn1.running_mean"],
            state["bn1.running_var"],
        ]
    )

    # fc1: its input is a flattened feature map. PyTorch numbered the inputs as
    # (channel, row, column), Keras as (row, column, channel): reorder the columns of the
    # PyTorch matrix before transposing it to Keras' (in, out).
    _, height, width, channels = keras_model.get_layer("flatten").input.shape
    weight = state["fc1.weight"]  # (out, channels * height * width)
    weight = weight.reshape(-1, channels, height, width).transpose(2, 3, 1, 0)
    keras_model.get_layer("fc1").set_weights(
        [weight.reshape(height * width * channels, -1), state["fc1.bias"]]
    )

    # fc2: a dense layer on a plain vector, a transposition is enough.
    keras_model.get_layer("fc2").set_weights([state["fc2.weight"].T, state["fc2.bias"]])
