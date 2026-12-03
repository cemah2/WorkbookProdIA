"""Contract of the report's numbers (milestone J6); scikit-learn is the oracle."""

import pytest
import torch
from sklearn.metrics import confusion_matrix as sk_confusion
from sklearn.metrics import precision_recall_fscore_support

from trivision.report import confusion_matrix, per_class_metrics, wilson_interval


def labels(seed: int, n: int = 200, k: int = 6):
    g = torch.Generator().manual_seed(seed)
    targets = torch.randint(0, k, (n,), generator=g)
    noise = torch.randint(0, k, (n,), generator=g)
    keep = torch.rand(n, generator=g) < 0.7
    return targets, torch.where(keep, targets, noise)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_confusion_matrix_like_scikit_learn(seed):
    targets, predictions = labels(seed)
    got = confusion_matrix(targets, predictions, 6)
    assert got.dtype == torch.int64
    assert got.tolist() == sk_confusion(targets, predictions, labels=range(6)).tolist()


def test_per_class_metrics_like_scikit_learn():
    targets, predictions = labels(3)
    predictions[predictions == 5] = 0  # class 5 is never predicted: precision 0/0 -> 0
    rows = per_class_metrics(confusion_matrix(targets, predictions, 6))
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=range(6), zero_division=0
    )
    assert [r["precision"] for r in rows] == pytest.approx(precision.tolist())
    assert [r["recall"] for r in rows] == pytest.approx(recall.tolist())
    assert [r["f1"] for r in rows] == pytest.approx(f1.tolist())
    assert [r["support"] for r in rows] == support.tolist()


def test_bad_labels():
    with pytest.raises(ValueError):
        confusion_matrix(torch.tensor([0, 6]), torch.tensor([0, 1]), 6)
    with pytest.raises(ValueError):
        confusion_matrix(torch.tensor([0, 1]), torch.tensor([0]), 6)


def test_wilson_interval():
    assert wilson_interval(45, 50) == pytest.approx((0.7864, 0.9565), abs=1e-4)
    low, high = wilson_interval(0, 20)
    assert low == 0 and 0.15 < high < 0.17, "not a single point at p = 0"
    low, high = wilson_interval(20, 20)
    assert high == pytest.approx(1.0) and 0.83 < low < 0.85
    with pytest.raises(ValueError):
        wilson_interval(5, 4)
