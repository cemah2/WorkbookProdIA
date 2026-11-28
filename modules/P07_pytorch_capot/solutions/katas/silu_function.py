"""P07 · A custom autograd Function, checked with gradcheck (P07.8).

Complete SiLUFunction and check_gradient in YOUR copy
(mon_travail/P07_pytorch_capot/katas/silu_function.py), then run:

    python -m pytest modules/P07_pytorch_capot/tests/test_silu_function.py -q

SiLU (also called Swish) is the activation silu(x) = x * sigmoid(x) (workbookIA ch. 17).
Writing its backward by hand lets you choose what is kept in memory between the forward and
the backward pass: here ONLY the input x, not sigmoid(x) nor the output (P07 §4).
"""

from collections.abc import Callable, Sequence

import torch
from torch.autograd import gradcheck


class SiLUFunction(torch.autograd.Function):
    """silu(x) = x * sigmoid(x), with a hand-written backward.

    Contract:
    - forward(ctx, x): returns x * sigmoid(x) (same shape and dtype as x) and saves ONLY x
      for the backward pass (ctx.save_for_backward(x)): one saved tensor, nothing else;
    - backward(ctx, grad_output): returns grad_output * silu'(x), recomputing sigmoid(x)
      from the saved x, where silu'(x) = s * (1 + x * (1 - s)) and s = sigmoid(x).
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x)
        return x * torch.sigmoid(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        s = torch.sigmoid(x)  # recomputed: cheaper in memory than saving it
        return grad_output * s * (1 + x * (1 - s))


def silu(x: torch.Tensor) -> torch.Tensor:
    """Provided: apply the custom Function (a Function is called through .apply)."""
    return SiLUFunction.apply(x)


def check_gradient(
    fn: Callable[[torch.Tensor], torch.Tensor], shape: Sequence[int], seed: int = 0
) -> bool:
    """Return True if the backward of fn matches finite differences, False otherwise.

    Draw the input x with torch.randn(*shape, generator=..., dtype=torch.float64,
    requires_grad=True), where the generator is torch.Generator().manual_seed(seed): drawn
    DIRECTLY in float64 (drawing in float32 then converting gives other values), because in
    float32 the rounding errors make gradcheck fail even for a correct backward. Then call
    torch.autograd.gradcheck on (fn, (x,)) with eps=1e-6 and atol=1e-4, WITHOUT raising
    on failure (raise_exception=False), and return its result as a bool.

    Example
    -------
    >>> check_gradient(silu, (3, 4))
    True
    """
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(*shape, generator=generator, dtype=torch.float64, requires_grad=True)
    return bool(gradcheck(fn, (x,), eps=1e-6, atol=1e-4, raise_exception=False))
