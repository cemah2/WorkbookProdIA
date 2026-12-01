"""P09 · Counting the FLOPs of a layer, forward and backward (P09.8).

A FLOP (floating-point operation) is one addition or one multiplication of real numbers.
Knowing how many a step needs tells how fast it could go at best on a given machine
(P09 §6), and whether a measured speed is good or poor.

Convention (the one of ``torch.utils.flop_counter.FlopCounterMode``, our oracle): only the
matrix products and convolutions are counted, and one multiply-add counts as 2 FLOPs; the
additions of biases, the activations and the losses are neglected.

Run the tests:
    python -m pytest modules/P09_entrainer_vite/tests/test_flops.py -q
"""

from collections.abc import Sequence
from itertools import pairwise


def linear_flops(batch: int, in_features: int, out_features: int) -> int:
    """FLOPs of the forward pass of ``nn.Linear(in_features, out_features)`` on ``batch`` rows.

    The product of a ``(batch, in_features)`` matrix by an ``(in_features, out_features)``
    matrix: ``2 * batch * in_features * out_features``.
    """
    return 2 * batch * in_features * out_features


def linear_training_flops(
    batch: int, in_features: int, out_features: int, input_requires_grad: bool = True
) -> int:
    """FLOPs of the forward AND backward passes of one ``nn.Linear`` layer.

    The backward pass computes the gradient of the weights (one more product of the same
    size as the forward one) and, only if the layer's input needs a gradient (any layer but
    the first, whose input is the data), the gradient of the input (one more). So 3 times
    the forward FLOPs, or 2 times for a first layer.
    """
    products = 3 if input_requires_grad else 2
    return products * linear_flops(batch, in_features, out_features)


def mlp_training_flops(batch: int, sizes: Sequence[int]) -> int:
    """FLOPs of one training step (forward and backward) of an MLP of ``nn.Linear`` layers.

    ``sizes`` lists the widths, input first: ``[784, 128, 10]`` is ``Linear(784, 128)``
    then ``Linear(128, 10)`` (activations in between are neglected). The first layer's
    input is the data, which needs no gradient.

    Raises:
        ValueError: if ``sizes`` has fewer than two widths.
    """
    if len(sizes) < 2:
        raise ValueError("an MLP needs at least an input and an output width")
    return sum(
        linear_training_flops(batch, n_in, n_out, input_requires_grad=(k > 0))
        for k, (n_in, n_out) in enumerate(pairwise(sizes))
    )


def conv2d_flops(
    batch: int,
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    out_height: int,
    out_width: int,
) -> int:
    """FLOPs of the forward pass of an ``nn.Conv2d`` (square kernel, ``groups=1``).

    Each of the ``batch * out_channels * out_height * out_width`` output values is a sum of
    ``in_channels * kernel_size ** 2`` products: 2 FLOPs per product (multiply and add).
    """
    outputs = batch * out_channels * out_height * out_width
    return 2 * outputs * in_channels * kernel_size**2


def six_n_p(n_params: int, n_examples: int) -> int:
    """The rule of thumb of chapter 23: about ``6 * P * N`` FLOPs for one epoch.

    2 FLOPs per parameter and example for the forward pass, about twice as many for the
    backward pass. Exact for an MLP whose first layer's input needs a gradient and whose
    biases are neglected; a good order of magnitude for dense layers (MLP, transformer),
    but NOT for a CNN, whose filters are reused at every position (P09 §6).
    """
    return 6 * n_params * n_examples
