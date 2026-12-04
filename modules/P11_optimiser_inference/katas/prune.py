"""P11 · Magnitude pruning: set the smallest weights to zero (P11.11).

Many weights of a trained network are close to 0: removing them changes the outputs little.
Unstructured pruning zeroes individual weights, the smallest in absolute value, either
across the whole model (global) or layer by layer (P11 §4). The lab (prune_teacher.py) prunes the
TriVision model with your functions and measures what it costs in accuracy, and what it
saves in time and in size.

Run the tests:
    python -m pytest modules/P11_optimiser_inference/tests/test_prune.py -q
"""

import torch
from torch import nn


def prunable_weights(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    """``(name, weight)`` of every ``nn.Conv2d`` and ``nn.Linear`` of ``model``.

    In the order of ``model.named_modules()``; the name is the module's name followed by
    ``".weight"`` (``"layer1.0.conv1.weight"``, ``"fc.weight"``). Biases and the parameters
    of BatchNorm layers are not pruned: they are few, and each one matters.
    """
    raise NotImplementedError("P11.11")


def magnitude_masks(
    model: nn.Module, sparsity: float, *, scope: str = "global"
) -> dict[str, torch.Tensor]:
    """Boolean masks, ``True`` = keep, one per prunable weight (same shape as the weight).

    - ``scope="global"``: all prunable weights are ranked together by ``|w|``; the
      ``k = round(sparsity * total)`` smallest are removed, wherever they are (``total`` is
      the number of prunable weights of the model);
    - ``scope="layer"``: in each weight separately, the ``round(sparsity * w.numel())``
      smallest ``|w|`` are removed.

    The k smallest are those given by ``torch.topk(..., k, largest=False)`` (the rule of
    ``torch.nn.utils.prune``, which also decides ties). ``round`` is Python's. The model is
    not modified.

    Raises:
        ValueError: if ``sparsity`` is outside [0, 1), or ``scope`` is neither ``"global"``
            nor ``"layer"``.
    """
    raise NotImplementedError("P11.11")


def apply_masks(model: nn.Module, masks: dict[str, torch.Tensor]) -> None:
    """Zero, in place, the weights whose mask is False (``weight *= mask`` under
    ``torch.no_grad()``). Every name of ``masks`` is a key of ``prunable_weights(model)``."""
    raise NotImplementedError("P11.11")


def sparsity_report(model: nn.Module) -> dict[str, float]:
    """The share of weights exactly equal to 0: ``"total"`` over all prunable weights, then
    one entry per prunable weight (its name, in the order of ``prunable_weights``).

    Values are Python floats between 0 and 1.
    """
    raise NotImplementedError("P11.11")
