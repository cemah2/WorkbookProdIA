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
    return [
        (f"{name}.weight", module.weight)
        for name, module in model.named_modules()
        if isinstance(module, nn.Conv2d | nn.Linear)
    ]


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
    if not 0 <= sparsity < 1:
        raise ValueError(f"sparsity must be in [0, 1), got {sparsity}")
    if scope not in ("global", "layer"):
        raise ValueError(f'scope must be "global" or "layer", got {scope!r}')
    weights = prunable_weights(model)
    if scope == "layer":
        return {name: _keep_largest(w.detach().abs().flatten(), sparsity).view_as(w)
                for name, w in weights}  # fmt: skip
    scores = torch.cat([w.detach().abs().flatten() for _, w in weights])
    keep = _keep_largest(scores, sparsity)
    masks, start = {}, 0
    for name, w in weights:
        masks[name] = keep[start : start + w.numel()].view_as(w)
        start += w.numel()
    return masks


def _keep_largest(scores: torch.Tensor, sparsity: float) -> torch.Tensor:
    """A boolean vector: False for the round(sparsity * n) smallest scores."""
    keep = torch.ones_like(scores, dtype=torch.bool)
    k = round(sparsity * scores.numel())
    if k > 0:
        keep[torch.topk(scores, k, largest=False).indices] = False
    return keep


def apply_masks(model: nn.Module, masks: dict[str, torch.Tensor]) -> None:
    """Zero, in place, the weights whose mask is False (``weight *= mask`` under
    ``torch.no_grad()``). Every name of ``masks`` is a key of ``prunable_weights(model)``."""
    weights = dict(prunable_weights(model))
    with torch.no_grad():
        for name, mask in masks.items():
            weights[name].mul_(mask)


def sparsity_report(model: nn.Module) -> dict[str, float]:
    """The share of weights exactly equal to 0: ``"total"`` over all prunable weights, then
    one entry per prunable weight (its name, in the order of ``prunable_weights``).

    Values are Python floats between 0 and 1.
    """
    weights = prunable_weights(model)
    zeros = {name: int((w == 0).sum()) for name, w in weights}
    total = sum(w.numel() for _, w in weights)
    report = {"total": sum(zeros.values()) / total if total else 0.0}
    report.update({name: zeros[name] / w.numel() for name, w in weights})
    return report
