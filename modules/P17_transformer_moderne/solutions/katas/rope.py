"""P17 · Rotary position embedding, RoPE (P17.5).

J. Su et al., "RoFormer" (2021), arXiv 2104.09864. The ``head_dim`` coordinates of a query
or a key are cut into ``head_dim / 2`` pairs; pair ``i`` of the vector at position ``p`` is
rotated by the angle ``p * θ_i``, with ``θ_i = base ** (-2i / head_dim)``. The score of a
rotated query at position m and a rotated key at position n then depends on the contents and
on ``n - m`` only (workbookIA B3, §203.5; workbookMaths MB3, §2 and §3).

The pairs follow the "rotate half" layout of Hugging Face transformers: pair ``i`` is made of
coordinates ``i`` and ``i + head_dim / 2`` (Meta's original code pairs neighbours ``2i`` and
``2i + 1``; the two layouts differ by a permutation of the coordinates).

Run the tests (a few seconds):
    python -m pytest modules/P17_transformer_moderne/tests/test_rope.py -q
"""

import torch


def rope_cos_sin(
    head_dim: int, positions: torch.Tensor, base: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """The cos and sin tables of RoPE, for the given positions.

    Args:
        head_dim: size of one attention head, even (64 or 128 in large models).
        positions: 1-D tensor of the T positions (integers 0, 1, 2… or any offset: with a
            KV cache, the new tokens start at the cache length).
        base: 10,000 in the paper and Llama 2; 500,000 in Llama 3; 1,000,000 in Qwen3.

    Computed in float32, in this order::

        inv_freq[i] = 1 / base ** (2i / head_dim)       for i = 0 … head_dim/2 - 1
        angles[t, i] = positions[t] * inv_freq[i]       shape (T, head_dim/2)
        cos = cat([cos(angles), cos(angles)], dim=-1)   shape (T, head_dim)
        sin = cat([sin(angles), sin(angles)], dim=-1)

    (Each angle is written twice: once for the first coordinate of its pair, in the first
    half, once for the second, in the second half.)

    Returns:
        ``(cos, sin)``, two float32 tensors of shape ``(T, head_dim)``.

    Raises:
        ValueError: if ``head_dim`` is odd or < 2, or ``positions`` is not 1-D.
    """
    if head_dim < 2 or head_dim % 2:
        raise ValueError(f"head_dim must be even and >= 2, got {head_dim}")
    if positions.dim() != 1:
        raise ValueError(f"positions must be 1-D, got shape {tuple(positions.shape)}")
    inv_freq = 1.0 / base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    angles = positions.to(torch.float32)[:, None] * inv_freq[None, :]  # (T, head_dim/2)
    angles = torch.cat([angles, angles], dim=-1)  # (T, head_dim)
    return angles.cos(), angles.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Provided: ``(x1, x2) -> (-x2, x1)`` on the two halves of the last axis.

    For pair ``i`` = (``x[i]``, ``x[i + d/2]``), this is the vector turned by 90 degrees;
    ``x * cos + rotate_half(x) * sin`` is then the rotation of every pair by its angle.
    """
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate every pair of ``x`` by the angle of its position.

    Args:
        x: queries or keys, shape ``(..., T, head_dim)``, usually ``(B, H, T, head_dim)``.
        cos, sin: the tables of ``rope_cos_sin`` for these T positions, ``(T, head_dim)``;
            they broadcast over the leading axes of ``x``.

    Returns:
        ``x * cos + rotate_half(x) * sin``, computed in float32 and cast back to ``x``'s dtype
        (same shape as ``x``). Position 0 leaves ``x`` unchanged; the length of every pair is
        kept.

    Raises:
        ValueError: if the last two axes of ``x`` are not ``cos.shape`` (T, head_dim).
    """
    if x.shape[-2:] != cos.shape or cos.shape != sin.shape:
        raise ValueError(
            f"x ends with {tuple(x.shape[-2:])} but cos and sin have shapes "
            f"{tuple(cos.shape)} and {tuple(sin.shape)}"
        )
    xf = x.float()
    return (xf * cos + rotate_half(xf) * sin).to(x.dtype)
