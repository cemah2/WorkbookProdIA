"""P08 · The expected initial loss, and a last layer initialized on the class priors (P08.9).

Before training, a classifier knows nothing: its first loss is predictable. Measuring it
takes one second and catches, before any training, wrong labels, unnormalized inputs or a
badly initialized last layer (P08 §4).

Run the tests:
    python -m pytest modules/P08_boucle_entrainement/tests/test_initial_loss.py -q
"""

import math
from collections.abc import Iterable, Sequence

import torch
import torch.nn.functional as F
from torch import nn


def class_frequencies(class_counts: Sequence[int]) -> torch.Tensor:
    """Frequency of each class: ``counts / counts.sum()``, float64, shape ``(C,)``.

    Raises:
        ValueError: if a count is not positive (a class without example has no
            frequency to learn), or if there is no class.
    """
    counts = torch.as_tensor(class_counts, dtype=torch.float64)
    if counts.numel() == 0 or bool((counts <= 0).any()):
        raise ValueError(f"every class needs at least one example, got counts {list(class_counts)}")
    return counts / counts.sum()


def expected_initial_loss(class_counts: Sequence[int], prior_bias: bool = False) -> float:
    """Cross-entropy, in nats, of an untrained classifier on data with these class counts.

    * ``prior_bias=False``: all logits are equal, so the model gives ``1/C`` to every class,
      and the loss is ``ln C`` whatever the class counts.
    * ``prior_bias=True``: the model gives every input the class frequencies ``p_k`` (its
      last bias is ``ln p_k``, its last weights are zero), and the loss is the entropy of the
      class distribution, ``-sum_k p_k ln p_k`` (never more than ``ln C``).

    Example: ``expected_initial_loss([50, 50])`` is ``ln 2 ≈ 0.693``;
    ``expected_initial_loss([90, 10], prior_bias=True)`` is about 0.325.

    Raises:
        ValueError: as ``class_frequencies``.
    """
    p = class_frequencies(class_counts)
    if not prior_bias:
        return math.log(len(p))
    return float(-(p * p.log()).sum())


def init_last_layer_with_priors(layer: nn.Linear, class_counts: Sequence[int]) -> None:
    """Initialize the last layer so that the untrained model predicts the class frequencies.

    Sets ``layer.weight`` to zeros and ``layer.bias`` to ``ln p_k`` (float32), in place and
    without recording anything in the autograd graph. Then, whatever the input, the softmax
    of the logits gives ``p_k``: the initial loss is the entropy of the classes, and the
    first steps are not spent learning how rare each class is (P08 §4).

    Raises:
        ValueError: if ``layer`` has no bias, or if ``layer.out_features`` differs from the
            number of classes.
    """
    if layer.bias is None:
        raise ValueError("the last layer has no bias: build it with bias=True")
    p = class_frequencies(class_counts)
    if layer.out_features != len(p):
        raise ValueError(f"the layer has {layer.out_features} outputs for {len(p)} classes")
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.copy_(p.log().to(layer.bias.dtype))


@torch.no_grad()
def measure_initial_loss(
    model: nn.Module, batches: Iterable[tuple[torch.Tensor, torch.Tensor]]
) -> float:
    """Mean cross-entropy (nats) of ``model`` over every example of ``batches``.

    ``batches`` yields ``(inputs, labels)`` pairs (a DataLoader works); ``model(inputs)``
    returns logits of shape ``(N, C)``. The mean is taken over **examples**, not over
    batches (the last batch can be smaller). The measure is made in evaluation mode and
    without gradients; the model is put back in its previous mode (train or eval)
    afterwards, and its parameters and buffers are unchanged.

    Raises:
        ValueError: if ``batches`` yields no example.
    """
    was_training = model.training
    model.eval()
    try:
        total, count = 0.0, 0
        for inputs, labels in batches:
            total += F.cross_entropy(model(inputs), labels, reduction="sum").item()
            count += len(labels)
    finally:
        model.train(was_training)
    if count == 0:
        raise ValueError("no example in batches")
    return total / count
