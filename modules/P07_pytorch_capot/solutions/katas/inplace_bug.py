"""P07 · The in-place operation that breaks autograd (P07.13, debugging).

This code runs... until the backward pass. Find and fix the bug in YOUR copy
(mon_travail/P07_pytorch_capot/katas/inplace_bug.py), then run:

    python -m pytest modules/P07_pytorch_capot/tests/test_inplace_bug.py -q

Start by reproducing the error message: what does autograd say, and about which operation?
"""

import torch


def softmax_rows(z: torch.Tensor) -> torch.Tensor:
    """Softmax of each row of z, numerically stable, differentiable.

    softmax(z)_ij = exp(z_ij - m_i) / sum_k exp(z_ik - m_i), where m_i is the maximum of row
    i (subtracting it changes nothing mathematically and avoids overflow, workbookIA ch. 17).
    z (shape (N, C)) is not modified; the result has the same shape; the gradient flows back
    to z.
    """
    shifted = z - z.max(dim=1, keepdim=True).values
    e = torch.exp(shifted)
    # FIX: exp saved its OUTPUT e for the backward pass (d exp(u) / du = exp(u)); dividing e
    # in place bumped its version and autograd refused to use it. A new tensor instead:
    return e / e.sum(dim=1, keepdim=True)


def sparse_gate(x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """sigmoid(x), with every value below threshold set to 0; differentiable.

    x is not modified; the gradient flows back to x where the gate is open (value kept) and
    is 0 where it was closed.
    """
    g = torch.sigmoid(x)
    # FIX: g[mask] = 0 is an IN-PLACE operation (an indexed assignment), on the output that
    # sigmoid saved for its backward (d sigmoid / dx = s * (1 - s)). Multiply by a mask instead:
    return g * (g >= threshold)
