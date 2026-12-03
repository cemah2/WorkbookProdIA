"""The numbers of the report: confusion matrix, per-class metrics, confidence intervals."""

import math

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
    targets, predictions = targets.long().flatten(), predictions.long().flatten()
    if targets.shape != predictions.shape:
        raise ValueError(f"targets {tuple(targets.shape)} and predictions "
                         f"{tuple(predictions.shape)} differ in shape")  # fmt: skip
    for name, labels in (("targets", targets), ("predictions", predictions)):
        if len(labels) and (labels.min() < 0 or labels.max() >= num_classes):
            raise ValueError(f"{name}: labels must be in [0, {num_classes})")
    flat = targets * num_classes + predictions
    return torch.bincount(flat, minlength=num_classes**2).reshape(num_classes, num_classes)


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
    out = []
    for k in range(confusion.shape[0]):
        true_positives = confusion[k, k].item()
        predicted, actual = confusion[:, k].sum().item(), confusion[k, :].sum().item()
        precision = true_positives / predicted if predicted else 0.0
        recall = true_positives / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out.append({"precision": precision, "recall": recall, "f1": f1, "support": int(actual)})
    return out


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
    if n < 1 or not 0 <= successes <= n:
        raise ValueError(f"need n >= 1 and 0 <= successes <= n, got {successes} and {n}")
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)
