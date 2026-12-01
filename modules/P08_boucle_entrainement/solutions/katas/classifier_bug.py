"""P08 · The classifier that learns too slowly, and never well (P08.14, debugging).

``train_classifier`` trains a small network on five well separated clouds of points.
The loss goes down at first, then stalls far above 0, whatever the number of epochs.
Find and fix the bug in YOUR copy (mon_travail/P08_boucle_entrainement/katas/classifier_bug.py),
then run:

    python -m pytest modules/P08_boucle_entrainement/tests/test_classifier_bug.py -q

Note the value where the loss stalls: it is not a coincidence.
"""

import torch
import torch.nn.functional as F
from torch import nn


def build_classifier(n_features: int, n_classes: int, hidden: int = 64) -> nn.Sequential:
    """A two-layer network whose forward pass returns one score per class."""
    return nn.Sequential(
        nn.Linear(n_features, hidden),
        nn.ReLU(),
        nn.Linear(hidden, n_classes),  # logits: F.cross_entropy applies the (log-)softmax itself
    )


def train_classifier(
    X: torch.Tensor,
    y: torch.Tensor,
    n_classes: int,
    epochs: int = 300,
    lr: float = 1e-2,
    seed: int = 0,
) -> tuple[nn.Sequential, list[float]]:
    """Full-batch training with Adam and the cross-entropy; returns the model and the losses.

    The model is ``build_classifier(X.shape[1], n_classes)``, built after
    ``torch.manual_seed(seed)``; each epoch makes one step on the whole of ``X``; the list
    holds the loss of each epoch (floats, before its step).
    """
    torch.manual_seed(seed)
    model = build_classifier(X.shape[1], n_classes)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(epochs):
        loss = F.cross_entropy(model(X), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return model, losses


def predict_proba(model: nn.Module, X: torch.Tensor) -> torch.Tensor:
    """Probability of each class for each row of ``X``: shape ``(N, C)``, rows sum to 1.

    Computed in eval mode, without gradients.
    """
    model.eval()
    with torch.no_grad():
        return F.softmax(model(X), dim=1)  # the softmax only to read probabilities
