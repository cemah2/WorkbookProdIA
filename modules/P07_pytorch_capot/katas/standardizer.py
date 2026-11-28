"""P07 · A module with buffers: a running standardizer (P07.9).

Complete RunningStandardizer in YOUR copy
(mon_travail/P07_pytorch_capot/katas/standardizer.py), then run:

    python -m pytest modules/P07_pytorch_capot/tests/test_standardizer.py -q

It is the heart of a batch normalization without its learnable scale and shift (workbookIA
ch. 20, §20.4.4): the tests compare it with nn.BatchNorm1d(num_features, affine=False).
"""

import torch
from torch import nn


class RunningStandardizer(nn.Module):
    """Standardize each feature of a batch, and keep running statistics for evaluation.

    Parameters
    ----------
    num_features : int
        The number F of features (columns) of the inputs, of shape (N, F).
    momentum : float
        Weight of the new batch in the running statistics (default 0.1).
    eps : float
        Added to the variance before the square root (default 1e-5).

    State (P07 §6): the module has NO parameter (nothing to learn), and three BUFFERS, all
    saved in state_dict and moved by .to(): running_mean (F zeros), running_var (F ones),
    num_batches_tracked (a 0-dimensional int64 tensor, starting at 0).

    forward(x), x of shape (N, F):
    - training mode (self.training is True): standardize x with the mean and the BIASED
      variance of THIS batch (divided by N); then, without recording the operation in the
      autograd graph, update running = (1 - momentum) * running + momentum * batch_stat,
      using the UNBIASED variance (divided by N - 1) for running_var, and add 1 to
      num_batches_tracked;
    - evaluation mode: standardize x with running_mean and running_var; change nothing.
    Standardizing means (x - mean) / sqrt(var + eps). Gradients flow back to x.

    Raises
    ------
    ValueError
        If x is not 2-dimensional with F columns, or if N < 2 in training mode (the
        variance of a single example is not defined).
    """

    def __init__(self, num_features: int, momentum: float = 0.1, eps: float = 1e-5) -> None:
        raise NotImplementedError("P07.9")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("P07.9")
