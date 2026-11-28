"""P07 · The straight-through estimator (P07.12).

Complete the functions in YOUR copy
(mon_travail/P07_pytorch_capot/katas/straight_through.py), then run:

    python -m pytest modules/P07_pytorch_capot/tests/test_straight_through.py -q

Rounding has a zero gradient almost everywhere: a network that rounds its weights cannot
learn through it. The straight-through estimator (STE) rounds in the forward pass and lets
the gradient pass unchanged in the backward pass, as if rounding were the identity (P07 §4).
Quantization-aware training (module P11) relies on it.
"""

import torch


class RoundSTE(torch.autograd.Function):
    """forward: torch.round(x) (half to even, like PyTorch); backward: the gradient unchanged."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return torch.round(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output  # straight through: as if d round(x) / dx were 1


def round_ste(x: torch.Tensor) -> torch.Tensor:
    """Provided: apply RoundSTE."""
    return RoundSTE.apply(x)


def round_ste_detach(x: torch.Tensor) -> torch.Tensor:
    """The same estimator, written WITHOUT a Function: one line with .detach().

    Hint of the contract: the value must be round(x), but the only path seen by autograd must
    be the identity x. x + (something detached) has the value x + something and the gradient
    of x.
    """
    return x + (torch.round(x) - x).detach()


def fake_quantize(
    x: torch.Tensor, scale: float, zero_point: int = 0, qmin: int = -128, qmax: int = 127
) -> torch.Tensor:
    """Simulate int8 quantization in float: quantize, then dequantize, differentiably.

    scale is the step of the grid; zero_point is the integer that represents the real 0
    (0 for a range centered on 0; another value, such as 128 with qmin=0 and qmax=255, to
    use all the integers when the values are not centered).
    q = clamp(round(x / scale) + zero_point, qmin, qmax), with the rounding done by the
    straight-through estimator; return (q - zero_point) * scale, a float tensor of the same
    shape. Values inside the range come back on the grid of step `scale` (error at most
    scale / 2); values outside are saturated to the extreme values.

    Gradient: 1 where x was inside the range (thanks to the STE), 0 where it was saturated
    (torch.clamp lets no gradient through outside [min, max]): exactly the behaviour of
    torch.fake_quantize_per_tensor_affine, used by the tests as the reference.
    """
    q = torch.clamp(round_ste(x / scale) + zero_point, qmin, qmax)
    return (q - zero_point) * scale
