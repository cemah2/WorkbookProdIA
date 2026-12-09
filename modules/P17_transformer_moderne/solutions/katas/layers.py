"""P17 · Two layers of the modern block: RMSNorm (P17.2) and the SwiGLU MLP (P17.3).

RMSNorm (B. Zhang and R. Sennrich, 2019) is the LayerNorm without its centering and without
its bias: every token is divided by the root mean square of its ``dim`` features, then
multiplied by a learned scale. SwiGLU (N. Shazeer, 2020) is the gated MLP of Llama: two
projections of the token, one passed through SiLU, multiplied element by element, then
projected back.

Run the tests (a few seconds):
    python -m pytest modules/P17_transformer_moderne/tests/test_layers.py -q
"""

import torch
import torch.nn.functional as F
from torch import nn

LOW_PRECISION = (torch.float16, torch.bfloat16)


class RMSNorm(nn.Module):
    """Root-mean-square normalization over the last axis, as ``torch.nn.RMSNorm``.

    ``RMSNorm(dim, eps=1e-6)`` holds one learned parameter, ``weight``, of shape ``(dim,)``,
    initialized to ones (an ``nn.Parameter``).

    ``forward(x)``, with ``x`` of shape ``(..., dim)``::

        y = x / sqrt(mean(x ** 2, over the last axis) + eps) * weight

    The normalization is computed in float32 when ``x`` is float16 or bfloat16 (their few
    bits would lose the small squares), in ``x``'s own dtype otherwise (float32, float64);
    the normalized tensor is cast back to ``x``'s dtype BEFORE the multiplication by
    ``weight`` (the order of Llama), and the product is returned in ``x``'s dtype (it would
    be float32 for a bfloat16 ``x`` and a float32 ``weight``). The output has the shape and
    dtype of ``x``.

    Example: ``RMSNorm(2)(torch.tensor([3.0, 4.0]))`` gives about ``[0.8485, 1.1314]``
    (the root mean square of 3 and 4 is sqrt(12.5) ≈ 3.5355).

    Raises:
        ValueError: if ``dim`` < 1 or ``eps`` < 0.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"dim must be at least 1, got {dim}")
        if eps < 0:
            raise ValueError(f"eps must be >= 0, got {eps}")
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        compute = x.float() if x.dtype in LOW_PRECISION else x
        normed = compute * torch.rsqrt(compute.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed.to(x.dtype) * self.weight).to(x.dtype)


def swiglu_hidden_dim(
    dim: int, multiple_of: int = 256, ffn_dim_multiplier: float | None = None
) -> int:
    """Hidden width of a SwiGLU MLP, by the rule of Llama's reference code.

    A GELU MLP of width ``4 * dim`` has ``8 * dim**2`` weights; SwiGLU has three matrices
    instead of two, so its width starts at two thirds of ``4 * dim`` to keep about the same
    count::

        hidden = int(2 * (4 * dim) / 3)
        if ffn_dim_multiplier is not None: hidden = int(ffn_dim_multiplier * hidden)
        hidden = the smallest multiple of ``multiple_of`` that is >= hidden

    Examples: ``swiglu_hidden_dim(4096)`` is 11008 (Llama 2 7B);
    ``swiglu_hidden_dim(4096, multiple_of=1024, ffn_dim_multiplier=1.3)`` is 14336
    (Llama 3 8B); ``swiglu_hidden_dim(256, multiple_of=32)`` is 704.

    Raises:
        ValueError: if ``dim`` < 1 or ``multiple_of`` < 1.
    """
    if dim < 1 or multiple_of < 1:
        raise ValueError(f"dim and multiple_of must be at least 1, got {dim} and {multiple_of}")
    hidden = int(2 * (4 * dim) / 3)
    if ffn_dim_multiplier is not None:
        hidden = int(ffn_dim_multiplier * hidden)
    return multiple_of * ((hidden + multiple_of - 1) // multiple_of)


class SwiGLU(nn.Module):
    """The gated MLP of Llama: ``w2(silu(w1(x)) * w3(x))``.

    ``SwiGLU(dim, hidden_dim)`` holds three ``nn.Linear`` layers WITHOUT bias, named as in
    Meta's code:

    * ``w1``: dim -> hidden_dim, the gate (``gate_proj`` in Hugging Face transformers);
    * ``w3``: dim -> hidden_dim, the values (``up_proj``);
    * ``w2``: hidden_dim -> dim, back to the model width (``down_proj``).

    ``forward(x)``, ``x`` of shape ``(..., dim)``, returns a tensor of the same shape, where
    ``silu(z) = z * sigmoid(z)`` (``F.silu``) and ``*`` is the element-wise product.
    The layer has ``3 * dim * hidden_dim`` parameters.

    Raises:
        ValueError: if ``dim`` < 1 or ``hidden_dim`` < 1.
    """

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        if dim < 1 or hidden_dim < 1:
            raise ValueError(f"dim and hidden_dim must be at least 1, got {dim} and {hidden_dim}")
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))
