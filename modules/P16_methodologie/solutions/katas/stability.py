"""P16 · Keep a training run stable: clip the gradient, spot the spikes (P16.7).

Reference implementation.

- ``clip_grad_norm`` does what ``torch.nn.utils.clip_grad_norm_`` does: measure the global
  norm of all the gradients, and scale them all down by the same factor when it is too large
  (workbookIA ch. 19, §19.9, did it in NumPy; here on the gradients of a PyTorch model).
- ``find_spikes`` finds the steps where a curve (the loss, the gradient norm) jumps far above
  its recent level: the "loss spikes" of a training run.

The lab (train.py) calls both at every step, and draws the spikes on the curves.

Run the tests (a few seconds):
    python -m pytest modules/P16_methodologie/tests/test_stability.py -q
"""

import math
import statistics
from collections.abc import Iterable, Sequence

import torch


def clip_grad_norm(
    parameters: torch.Tensor | Iterable[torch.Tensor],
    max_norm: float,
    norm_type: float = 2.0,
    error_if_nonfinite: bool = False,
) -> torch.Tensor:
    """Scale the gradients in place so that their global norm is at most ``max_norm``.

    ``parameters``: a tensor or an iterable of tensors (``model.parameters()``); those whose
    ``.grad`` is ``None`` are ignored. With ``g_1 … g_k`` their gradients:

    1. ``total = ‖(‖g_1‖_p, …, ‖g_k‖_p)‖_p``, the p-norm of the p-norms (p = ``norm_type``,
       ``float("inf")`` for the largest absolute value): the norm of all the gradients put end
       to end. Without any gradient, ``total`` is ``torch.tensor(0.0)``.
    2. If ``total`` is NaN or infinite and ``error_if_nonfinite``: raise ``RuntimeError``.
    3. ``coef = min(max_norm / (total + 1e-6), 1.0)``; every gradient is multiplied **in
       place** by ``coef`` (the same factor for all: the direction does not change). A
       non-finite ``total`` thus spreads NaN into the gradients, as in PyTorch.

    Returns ``total``, the norm **before** clipping, as a 0-dimensional float tensor: watch it
    during training, its jumps announce trouble. Same result as
    ``torch.nn.utils.clip_grad_norm_`` (without calling it).

    Raises:
        ValueError: if ``max_norm`` <= 0 or ``norm_type`` <= 0.
        RuntimeError: as described in step 2.
    """
    if max_norm <= 0:
        raise ValueError(f"max_norm must be > 0, got {max_norm}")
    if norm_type <= 0:
        raise ValueError(f"norm_type must be > 0, got {norm_type}")
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    norms = torch.stack([torch.linalg.vector_norm(g, norm_type) for g in grads])
    total = torch.linalg.vector_norm(norms, norm_type)
    if error_if_nonfinite and not torch.isfinite(total):
        raise RuntimeError(
            f"The total norm of order {norm_type} of the gradients is non-finite ({total.item()})"
        )
    coef = torch.clamp(max_norm / (total + 1e-6), max=1.0)
    with torch.no_grad():
        for g in grads:
            g.mul_(coef.to(g.dtype))
    return total


def find_spikes(values: Sequence[float], window: int = 50, factor: float = 3.0) -> list[int]:
    """Indices of the spikes of a training curve.

    Step ``i`` (``i >= window``) is a spike when ``values[i]`` is NaN or infinite, or when
    ``values[i] > factor * median(values[i - window : i])``: far above the median of the
    ``window`` previous values (the median, unlike the mean, ignores a few earlier spikes).
    The first ``window`` steps are never reported (no history yet). Non-finite values in the
    window are left out of the median; if none is left, a finite ``values[i]`` is not compared
    (not a spike), while a NaN or infinite ``values[i]`` is still reported.

    Returns the indices in increasing order (Python ints).

    Raises:
        ValueError: if ``window`` < 1 or ``factor`` <= 0.

    Example:
        >>> find_spikes([1.0, 1.1, 0.9, 1.0, 5.0, 1.0], window=3, factor=3.0)
        [4]
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if factor <= 0:
        raise ValueError(f"factor must be > 0, got {factor}")
    values = [float(v) for v in values]
    spikes = []
    for i in range(window, len(values)):
        if not math.isfinite(values[i]):
            spikes.append(i)
            continue
        history = [v for v in values[i - window : i] if math.isfinite(v)]
        if history and values[i] > factor * statistics.median(history):
            spikes.append(i)
    return spikes
