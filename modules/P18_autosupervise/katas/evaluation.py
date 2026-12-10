"""P18.9 · Evaluate a frozen representation: standardization, weighted k-NN, linear probe.

Kata: replace each ``raise NotImplementedError`` with your code.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: F401 (you will need it)
from torch import nn


def standardize(
    train: torch.Tensor, *others: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, ...]:
    """Standardize features with the statistics of the training set only.

    Args:
        train: the training features, shape (N, D).
        *others: other feature sets (validation, test…), shape (M, D) each.
        eps: added to the standard deviation.

    Returns:
        ``(train_std, *others_std)``: each set minus the per-column mean of ``train``, divided
        by the per-column standard deviation of ``train`` (population formula, ``unbiased=
        False``) plus eps. The validation and test sets never contribute to the statistics.

    Raises:
        ValueError: if a tensor is not 2D or does not have D columns.
    """
    raise NotImplementedError("P18.9")


def knn_classify(
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    query_feats: torch.Tensor,
    k: int = 20,
    temperature: float = 0.07,
    num_classes: int | None = None,
) -> torch.Tensor:
    """Weighted k-nearest-neighbor classification with the cosine similarity (DINO's protocol).

    Args:
        train_feats: the features of the labeled images, shape (N, D).
        train_labels: their classes, shape (N,), integers in [0, num_classes).
        query_feats: the features to classify, shape (Q, D).
        k: the number of neighbors, 1 <= k <= N.
        temperature: tau > 0; a neighbor of cosine similarity s weighs ``exp(s / tau)``.
        num_classes: the number of classes; if None, ``train_labels.max() + 1``.

    Returns:
        The predicted classes, shape (Q,), long. For each query: its k most similar training
        images (cosine of the features), each voting for its class with weight
        ``exp(s / tau)``; the class with the largest total wins (the smallest class index in
        case of an exact tie).

    Raises:
        ValueError: if the shapes do not match, if k is outside [1, N], or if the temperature
            is not positive.
    """
    raise NotImplementedError("P18.9")


def linear_probe(
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    num_classes: int,
    weight_decay: float = 1e-3,
    max_iter: int = 500,
) -> nn.Linear:
    """Train a linear probe: a multinomial logistic regression on frozen features.

    Minimizes ``mean cross-entropy + weight_decay / 2 * ||W||^2`` (the bias is not penalized)
    with full-batch L-BFGS (``torch.optim.LBFGS`` with ``line_search_fn="strong_wolfe"``: at
    each iteration, a line search picks a step length that decreases the loss enough), starting
    from zero weights. The problem is convex: the solution does not depend on the start, and it is
    the one of scikit-learn's ``LogisticRegression(C=1 / (N * weight_decay))``.

    Args:
        train_feats: shape (N, D), already standardized if needed. They may come from
            ``torch.inference_mode()``: the function works on a copy.
        train_labels: shape (N,), integers in [0, num_classes).
        num_classes: K.
        weight_decay: the L2 coefficient, > 0.
        max_iter: the maximum number of L-BFGS iterations.

    Returns:
        A trained ``nn.Linear(D, K)``, float32, whose parameters have ``requires_grad=False``.

    Raises:
        ValueError: if the shapes do not match or weight_decay is not positive.
    """
    raise NotImplementedError("P18.9")
