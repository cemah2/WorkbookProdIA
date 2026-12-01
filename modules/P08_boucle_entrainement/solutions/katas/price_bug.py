"""P08 · The loss that explodes, then turns into NaN without a word (P08.16, debugging).

``train_price_model`` fits the price of a lot of objects from four measures, by full-batch
gradient descent. It returns a list of losses that grows, overflows to ``inf``, then turns to
``nan``, and the training goes on to the end as if nothing happened. Fix it in YOUR copy
(mon_travail/P08_boucle_entrainement/katas/price_bug.py), in two ways:

1. a guard: training must stop at the first loss that is not finite, with an explicit error;
2. a default learning rate with which the training converges.

    python -m pytest modules/P08_boucle_entrainement/tests/test_price_bug.py -q
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


def train_price_model(
    X: torch.Tensor, y: torch.Tensor, lr: float = 0.05, epochs: int = 300, seed: int = 0
) -> tuple[nn.Linear, list[float]]:
    """Fit ``y ≈ X w + b`` (mean squared error) by full-batch gradient descent (SGD).

    X has shape (N, D), y shape (N,). The model is ``nn.Linear(D, 1)`` built after
    ``torch.manual_seed(seed)``; each epoch makes one step on the whole data set. Returns the
    model and the list of the losses (floats, each measured before its step).

    Raises:
        FloatingPointError: as soon as a loss is not finite (NaN or infinite), with a message
            that gives the epoch (from 1) and the learning rate; nothing is updated with that
            loss.
    """
    # lr: plain gradient descent on a quadratic loss diverges when lr > 2 / λmax, where λmax is
    # the largest eigenvalue of the Hessian 2 Xᵀ X / N (bias column included). For the test
    # data, λmax ≈ 15.9, so the limit is ≈ 0.126: 0.5 diverged, 0.05 converges.
    torch.manual_seed(seed)
    model = nn.Linear(X.shape[1], 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    losses = []
    for epoch in range(1, epochs + 1):
        loss = F.mse_loss(model(X).squeeze(1), y)
        value = loss.item()
        if not math.isfinite(value):  # the guard: stop loudly, before the update
            raise FloatingPointError(f"non-finite loss ({value}) at epoch {epoch} with lr={lr}")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(value)
    return model, losses
