"""P18.9 · Evaluate a frozen representation: standardization, weighted k-NN, linear probe.

Reference solution.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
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
    if train.ndim != 2 or any(o.ndim != 2 or o.shape[1] != train.shape[1] for o in others):
        raise ValueError("all feature sets must have shape (rows, D) with the same D")
    mean = train.mean(dim=0)
    std = train.std(dim=0, unbiased=False) + eps
    return tuple((x - mean) / std for x in (train, *others))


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
    if (
        train_feats.ndim != 2
        or query_feats.ndim != 2
        or train_feats.shape[1] != query_feats.shape[1]
    ):
        raise ValueError("train_feats and query_feats must have shapes (N, D) and (Q, D)")
    if train_labels.shape != (train_feats.shape[0],):
        raise ValueError(f"train_labels must have shape ({train_feats.shape[0]},)")
    if not 1 <= k <= train_feats.shape[0]:
        raise ValueError(f"k must be in [1, {train_feats.shape[0]}], got {k}")
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    if num_classes is None:
        num_classes = int(train_labels.max()) + 1
    similarity = F.normalize(query_feats, dim=1) @ F.normalize(train_feats, dim=1).T  # (Q, N)
    top_sim, top_idx = similarity.topk(k, dim=1)
    weights = (top_sim / temperature).exp()
    votes = torch.zeros(len(query_feats), num_classes, dtype=weights.dtype, device=weights.device)
    votes.scatter_add_(1, train_labels[top_idx].long(), weights)
    return votes.argmax(dim=1)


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
    if train_feats.ndim != 2 or train_labels.shape != (train_feats.shape[0],):
        raise ValueError("expected train_feats (N, D) and train_labels (N,)")
    if weight_decay <= 0:
        raise ValueError(f"weight_decay must be positive, got {weight_decay}")
    x = train_feats.detach().float().clone()  # a normal tensor, even from inference mode
    y = train_labels.detach().long().clone()
    probe = nn.Linear(x.shape[1], num_classes)
    nn.init.zeros_(probe.weight)
    nn.init.zeros_(probe.bias)
    optimizer = torch.optim.LBFGS(
        probe.parameters(),
        lr=1.0,
        max_iter=max_iter,
        history_size=20,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = F.cross_entropy(probe(x), y) + weight_decay / 2 * probe.weight.pow(2).sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        optimizer.step(closure)
    probe.requires_grad_(False)
    return probe
