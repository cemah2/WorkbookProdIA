"""P15 · Two training tricks from their papers: label smoothing (P15.7) and mixup (P15.8).

Reference implementation.

- Label smoothing: Szegedy et al., "Rethinking the Inception Architecture for Computer
  Vision" (arXiv 1512.00567), §7: the target becomes ``(1 - ε) · one_hot(y) + ε / K``.
  PyTorch implements the same rule in ``F.cross_entropy(..., label_smoothing=ε)``.
- Mixup: Zhang et al., "mixup: Beyond Empirical Risk Minimization" (arXiv 1710.09412):
  ``x̂ = λ x_i + (1 - λ) x_j``, ``ŷ = λ y_i + (1 - λ) y_j``, ``λ ~ Beta(α, α)``, with the pairs
  (i, j) made by a random permutation of the batch (their code, Figure 1 and GitHub).

Run the tests (a few seconds):
    python -m pytest modules/P15_papier_code/tests/test_tricks.py -q
"""

import numpy as np
import torch
import torch.nn.functional as F

REDUCTIONS = ("mean", "sum", "none")


def _check_targets(targets: torch.Tensor, num_classes: int, ignore_index: int | None) -> None:
    kept = targets if ignore_index is None else targets[targets != ignore_index]
    if kept.numel() and (kept.min() < 0 or kept.max() >= num_classes):
        raise ValueError(
            f"targets must be in [0, {num_classes - 1}], got values from "
            f"{int(kept.min())} to {int(kept.max())}"
        )


def smooth_targets(targets: torch.Tensor, num_classes: int, epsilon: float) -> torch.Tensor:
    """Turn class indices into the smoothed target distributions of Szegedy et al.

    ``targets``: (N,) int64 class indices in ``[0, num_classes)``. Returns a (N, num_classes)
    float32 tensor where row i is ``(1 - epsilon) · one_hot(targets[i]) + epsilon / num_classes``:
    the true class gets ``1 - epsilon + epsilon / num_classes``, every other class
    ``epsilon / num_classes``, and each row sums to 1. ``epsilon = 0`` gives the one-hot vectors.

    Raises:
        ValueError: if ``epsilon`` is not in [0, 1], ``num_classes`` < 1, ``targets`` is not
            1-D, or a target is outside ``[0, num_classes)``.

    Example:
        >>> smooth_targets(torch.tensor([2]), 4, 0.1)
        tensor([[0.0250, 0.0250, 0.9250, 0.0250]])
    """
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError(f"epsilon must be in [0, 1], got {epsilon}")
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}")
    if targets.ndim != 1:
        raise ValueError(f"targets must be 1-D (N,), got shape {tuple(targets.shape)}")
    _check_targets(targets, num_classes, None)
    one_hot = F.one_hot(targets.long(), num_classes).float()
    return (1.0 - epsilon) * one_hot + epsilon / num_classes


def label_smoothing_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    epsilon: float = 0.1,
    reduction: str = "mean",
    ignore_index: int = -100,
) -> torch.Tensor:
    """Cross-entropy against the smoothed targets, equal to PyTorch's ``label_smoothing``.

    ``logits``: (N, K) float, unnormalized scores. ``targets``: (N,) int64 class indices.
    For row i, with ``log_p = log_softmax(logits[i])``::

        loss_i = -(1 - epsilon) · log_p[targets[i]] - (epsilon / K) · Σ_k log_p[k]

    which is the cross-entropy ``-Σ_k q_k log_p[k]`` with ``q = smooth_targets(...)``.
    Compute ``log_p`` with a stable log-softmax (logits of ±1000 must give a finite loss).

    Rows whose target equals ``ignore_index`` are ignored: their loss is 0 with
    ``reduction="none"``, and they count neither in the sum nor in the denominator of the mean.

    ``reduction``: ``"mean"`` (sum over the kept rows divided by their number; NaN when no row
    is kept, like PyTorch), ``"sum"``, or ``"none"`` (a (N,) tensor). The result must equal
    ``F.cross_entropy(logits, targets, label_smoothing=epsilon, reduction=reduction,
    ignore_index=ignore_index)`` (to 1e-6), but must not call it.

    Raises:
        ValueError: if ``logits`` is not 2-D, ``targets`` is not (N,), ``epsilon`` is not in
            [0, 1], ``reduction`` is unknown, or a kept target is outside ``[0, K)``.
    """
    if logits.ndim != 2:
        raise ValueError(f"logits must be 2-D (N, K), got shape {tuple(logits.shape)}")
    if targets.shape != logits.shape[:1]:
        raise ValueError(
            f"targets must have shape ({logits.shape[0]},), got {tuple(targets.shape)}"
        )
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError(f"epsilon must be in [0, 1], got {epsilon}")
    if reduction not in REDUCTIONS:
        raise ValueError(f"reduction must be one of {REDUCTIONS}, got {reduction!r}")
    num_classes = logits.shape[1]
    _check_targets(targets, num_classes, ignore_index)

    keep = targets != ignore_index
    safe = torch.where(keep, targets, torch.zeros_like(targets)).long()  # valid index everywhere
    log_p = F.log_softmax(logits, dim=1)  # log p = z - logsumexp(z): no overflow
    nll = -log_p.gather(1, safe[:, None]).squeeze(1)  # -log p[true class]
    uniform = -log_p.mean(dim=1)  # -(1/K) Σ_k log p[k]
    loss = torch.where(keep, (1.0 - epsilon) * nll + epsilon * uniform, 0.0)
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.sum() / keep.sum()  # 0/0 = NaN when every row is ignored, as in PyTorch


def sample_mixup(
    batch_size: int, alpha: float, rng: np.random.Generator
) -> tuple[float, torch.Tensor]:
    """Draw the mixing coefficient and the pairing of one mixup batch.

    In this order (the order makes a run reproducible): ``lam = rng.beta(alpha, alpha)``, then
    ``index = rng.permutation(batch_size)``. Returns ``(lam, index)`` with ``lam`` a Python
    float in [0, 1] and ``index`` an int64 tensor of shape (batch_size,): example i will be
    mixed with example ``index[i]``.

    ``alpha = 0`` means "no mixup": return ``(1.0, torch.arange(batch_size))`` without using
    ``rng``.

    Raises:
        ValueError: if ``alpha`` < 0 or ``batch_size`` < 1.
    """
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if alpha == 0:
        return 1.0, torch.arange(batch_size)
    lam = float(rng.beta(alpha, alpha))
    index = torch.from_numpy(rng.permutation(batch_size)).long()
    return lam, index


def mix(
    x: torch.Tensor, y: torch.Tensor, lam: float, index: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mix a batch with a permutation of itself (mixup, equations 7 and 8 of Bag of Tricks).

    ``x``: (N, …) floating-point inputs; ``y``: (N,) int64 labels; ``index``: (N,) int64.
    Returns ``(mixed_x, y_a, y_b)`` with ``mixed_x = lam · x + (1 - lam) · x[index]``,
    ``y_a = y`` and ``y_b = y[index]``. The labels are not mixed here: the loss does it
    (``mixup_loss``), which avoids building (N, K) soft targets.

    Raises:
        ValueError: if ``lam`` is not in [0, 1], ``x`` is not floating point, or ``x``, ``y``
            and ``index`` do not have the same first dimension.
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f"lam must be in [0, 1], got {lam}")
    if not x.is_floating_point():
        raise ValueError(f"x must be floating point (convert uint8 images first), got {x.dtype}")
    if not len(x) == len(y) == len(index):
        raise ValueError(
            f"x, y and index must have the same length, got {len(x)}, {len(y)}, {len(index)}"
        )
    mixed = lam * x + (1.0 - lam) * x[index]
    return mixed, y, y[index]


def mixup_loss(
    logits: torch.Tensor,
    y_a: torch.Tensor,
    y_b: torch.Tensor,
    lam: float,
    epsilon: float = 0.0,
) -> torch.Tensor:
    """The mixup loss: ``lam · CE(logits, y_a) + (1 - lam) · CE(logits, y_b)`` (batch means).

    ``CE`` is the cross-entropy with label smoothing ``epsilon`` (0: none), mean over the
    batch: ``F.cross_entropy(..., label_smoothing=epsilon)`` or your
    ``label_smoothing_cross_entropy``. Since the cross-entropy is linear in the target, this
    equals the cross-entropy against the mixed soft target ``lam · q(y_a) + (1 - lam) · q(y_b)``.

    Raises:
        ValueError: if ``lam`` is not in [0, 1].
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError(f"lam must be in [0, 1], got {lam}")
    loss_a = F.cross_entropy(logits, y_a, label_smoothing=epsilon)
    loss_b = F.cross_entropy(logits, y_b, label_smoothing=epsilon)
    return lam * loss_a + (1.0 - lam) * loss_b
