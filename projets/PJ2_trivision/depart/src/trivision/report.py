"""The numbers of the report: confusion matrix, per-class metrics, confidence intervals."""

import math  # noqa: F401 (for the code you write)

import torch


def confusion_matrix(
    targets: torch.Tensor, predictions: torch.Tensor, num_classes: int
) -> torch.Tensor:
    """Count matrix (num_classes, num_classes), int64: row = true class, column = predicted.

    ``matrix[i, j]`` is the number of examples of true class ``i`` predicted as class ``j``; the
    diagonal holds the correct predictions.

    Raises:
        ValueError: if the two tensors differ in shape, or a label is outside [0, num_classes).
    """
    raise NotImplementedError("PJ2 J6")


def per_class_metrics(confusion: torch.Tensor) -> list[dict[str, float]]:
    """Precision, recall, F1 and support of each class, from a confusion matrix.

    For class ``k``: precision = correct predictions of ``k`` / predictions of ``k`` (column
    sum); recall = correct predictions of ``k`` / true examples of ``k`` (row sum); F1 = their
    harmonic mean; support = row sum. A ratio whose denominator is 0 is 0.0 (scikit-learn's
    ``zero_division=0``).

    Returns:
        one dict per class, in order: ``{"precision", "recall", "f1", "support"}`` (support is an
        int).
    """
    raise NotImplementedError("PJ2 J6")


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval of a proportion (95 % with z = 1.96), as in PJ1.

    With ``p = successes / n``: centre ``(p + z²/2n) / (1 + z²/n)``, half-width
    ``z * sqrt(p(1-p)/n + z²/4n²) / (1 + z²/n)``. Unlike ``p ± z sqrt(p(1-p)/n)``, it stays in
    [0, 1] and does not shrink to a point when ``p`` is 0 or 1.

    Raises:
        ValueError: if ``n`` < 1 or ``successes`` not in [0, n].

    Example:
        >>> [round(v, 3) for v in wilson_interval(45, 50)]
        [0.786, 0.957]
    """
    raise NotImplementedError("PJ2 J3")
