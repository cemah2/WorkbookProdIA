"""P07 · The forgotten zero_grad (P07.14, debugging).

This linear regression trains... badly. Find and fix the bug in YOUR copy
(mon_travail/P07_pytorch_capot/katas/zero_grad_bug.py), then run:

    python -m pytest modules/P07_pytorch_capot/tests/test_zero_grad_bug.py -q

Start by printing the losses, epoch by epoch: how do they evolve?
"""

import torch
import torch.nn.functional as F
from torch import nn


def train_regression(
    X: torch.Tensor, y: torch.Tensor, epochs: int = 200, lr: float = 0.1, seed: int = 0
) -> tuple[nn.Linear, list[float]]:
    """Fit y ≈ X w + b by full-batch gradient descent on the mean squared error.

    X has shape (N, D), y shape (N,). The model is nn.Linear(D, 1), initialized after
    torch.manual_seed(seed); the optimizer is SGD with learning rate lr; each epoch makes one
    step on the whole data set. Returns the model and the list of the epochs' losses (floats,
    computed before the step of their epoch).
    """
    torch.manual_seed(seed)
    model = nn.Linear(X.shape[1], 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    losses = []
    for _ in range(epochs):
        optimizer.zero_grad()  # FIX: .grad ACCUMULATES; without this line, each step used the
        # sum of all the gradients since the start: the weights overshoot and oscillate
        prediction = model(X).squeeze(1)
        loss = F.mse_loss(prediction, y)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return model, losses
