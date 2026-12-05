"""Tests of the kata P13.6: port a PyTorch model to Keras 3 (port.py).

Oracle: the PyTorch network itself, in eval mode. The Keras backend is JAX unless the
environment variable KERAS_BACKEND says otherwise (it must be set before Keras is imported).
"""

import os

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def make_pair(port, num_classes=6, height=12, width=16, seed=0):
    """A PyTorch network with non-trivial weights and statistics, and an empty Keras twin."""
    torch.manual_seed(seed)
    net = port.TorchNet(num_classes, height, width)
    with torch.no_grad():  # batch norm statistics far from their defaults (0 and 1)
        net.bn1.running_mean.uniform_(-0.5, 0.5)
        net.bn1.running_var.uniform_(0.5, 2.0)
        net.bn1.weight.uniform_(0.5, 1.5)
        net.bn1.bias.uniform_(-0.3, 0.3)
    net.eval()
    return net, port.build_keras_net(num_classes, height, width)


def images(n=5, height=12, width=16, seed=1) -> np.ndarray:
    return np.random.default_rng(seed).random((n, 3, height, width), dtype=np.float32)


def torch_out(module, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return module(torch.from_numpy(x)).numpy()


def keras_out(model, layer_name, x_last: np.ndarray) -> np.ndarray:
    """The output of one layer of the Keras model (inference mode), as NumPy."""
    sub = keras.Model(model.input, model.get_layer(layer_name).output)
    return keras.ops.convert_to_numpy(sub(x_last, training=False))


def test_to_channels_last(kata):
    port = kata("port")
    x = images(2)
    before = x.copy()
    got = port.to_channels_last(x)
    if not isinstance(got, np.ndarray) or got.shape != (2, 12, 16, 3):
        shape = getattr(got, "shape", None)
        fail(f"to_channels_last (2, 3, 12, 16) : attendu un tableau (2, 12, 16, 3), obtenu {shape}")
    if not np.array_equal(got, np.transpose(x, (0, 2, 3, 1))):
        fail(
            "to_channels_last : attendu got[n, h, w, c] == x[n, c, h, w], obtenu d'autres "
            "valeurs ; un reshape garde l'ordre des nombres et mélange les pixels"
        )
    if not np.array_equal(x, before):
        fail("to_channels_last : attendu l'entrée intacte, obtenu une entrée modifiée")
    if got.dtype != x.dtype or not got.flags["C_CONTIGUOUS"]:
        fail(
            f"to_channels_last : attendu un nouveau tableau contigu de type {x.dtype}, obtenu "
            f"le type {got.dtype}, contigu : {got.flags['C_CONTIGUOUS']}"
        )


def test_to_channels_last_refuses_other_shapes(kata, expect_error):
    port = kata("port")
    expect_error(ValueError, lambda: port.to_channels_last(np.zeros((3, 12, 16))), "une image 3-D")


def test_the_first_convolution(kata):
    port = kata("port")
    net, model = make_pair(port)
    port.copy_torch_to_keras(net, model)
    x = images()
    want = np.transpose(torch_out(net.conv1, x), (0, 2, 3, 1))
    got = keras_out(model, "conv1", np.transpose(x, (0, 2, 3, 1)))
    error = float(np.abs(got - want).max())
    if error > 1e-5:
        fail(
            f"sortie de conv1 : attendu celle de PyTorch (en NHWC) à 1e-5 près, obtenu un écart "
            f"de {error:.3g} ; un noyau de convolution : (out, in, kh, kw) en PyTorch, "
            f"(kh, kw, in, out) en Keras"
        )


def test_the_batch_normalization(kata):
    port = kata("port")
    net, model = make_pair(port)
    port.copy_torch_to_keras(net, model)
    x = images()
    want = np.transpose(torch_out(lambda t: net.bn1(net.conv1(t)), x), (0, 2, 3, 1))
    got = keras_out(model, "bn1", np.transpose(x, (0, 2, 3, 1)))
    error = float(np.abs(got - want).max())
    if error > 1e-5:
        fail(
            f"sortie de bn1 (mode inférence) : attendu celle de PyTorch à 1e-5 près, obtenu un "
            f"écart de {error:.3g} ; compare l'ordre de layer.get_weights() avec les noms du "
            f"state_dict de PyTorch"
        )


def conv2_torch(net, x):
    """The output of conv2 in PyTorch, given the images x (the layers before it included)."""
    return torch_out(lambda t: net.conv2(net.pool(torch.relu(net.bn1(net.conv1(t))))), x)


def test_the_second_convolution(kata):
    port = kata("port")
    net, model = make_pair(port)
    port.copy_torch_to_keras(net, model)
    x = images()
    want = np.transpose(conv2_torch(net, x), (0, 2, 3, 1))
    error = float(np.abs(keras_out(model, "conv2", np.transpose(x, (0, 2, 3, 1))) - want).max())
    if error > 1e-5:
        fail(
            f"sortie de conv2 : attendu celle de PyTorch (en NHWC) à 1e-5 près, obtenu un écart "
            f"de {error:.3g} ; conv2 a un noyau ET un biais (regarde layer.get_weights())"
        )


@pytest.mark.parametrize("num_classes, height, width", [(6, 12, 16), (3, 8, 20)])
def test_the_whole_network(kata, num_classes, height, width):
    port = kata("port")
    net, model = make_pair(port, num_classes, height, width)
    port.copy_torch_to_keras(net, model)
    x = images(7, height, width)
    x_last = np.transpose(x, (0, 2, 3, 1))
    want = torch_out(net, x)
    got = keras.ops.convert_to_numpy(model(x_last, training=False))
    error = float(np.abs(got - want).max())
    if error <= 1e-4:
        return
    conv2_keras = keras_out(model, "conv2", x_last)
    conv2_ok = np.abs(conv2_keras - np.transpose(conv2_torch(net, x), (0, 2, 3, 1))).max() <= 1e-5
    hint = (
        "les convolutions et la batchnorm sont justes : l'écart vient de fc1 ou fc2 ; dans quel "
        "ordre PyTorch et Keras aplatissent-ils une carte de caractéristiques ?"
        if conv2_ok
        else "l'écart commence avant l'aplatissement : vois les tests de conv1, bn1 et conv2"
    )
    fail(
        f"logits ({num_classes} classes, images {height}×{width}) : attendu ceux de PyTorch à "
        f"1e-4 près, obtenu un écart de {error:.3g} ; {hint}"
    )


def test_the_torch_model_is_not_modified(kata):
    port = kata("port")
    net, model = make_pair(port)
    before = {name: tensor.clone() for name, tensor in net.state_dict().items()}
    port.copy_torch_to_keras(net, model)
    changed = [
        name for name, tensor in net.state_dict().items() if not torch.equal(tensor, before[name])
    ]
    if changed:
        fail(f"réseau PyTorch : attendu intact, obtenu des tenseurs modifiés : {changed}")
