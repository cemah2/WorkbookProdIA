"""P19.6 · The fused softmax in Triton: one row per program, then the online softmax.

Reference solution.

Without a GPU, Triton's interpreter (``TRITON_INTERPRET=1``, set below) runs the kernels on
the CPU with NumPy: exact, but far too slow to measure anything.
"""

from __future__ import annotations

import os

import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")  # no GPU: run the kernels on the CPU

import triton  # noqa: E402
import triton.language as tl  # noqa: E402

# A guard: at this length, the compiled kernel already spills registers (lab, step D); use
# online_softmax for long rows.
MAX_FUSED_COLS = 65536


@triton.jit
def softmax_kernel(
    out_ptr, in_ptr, in_row_stride, out_row_stride, n_cols, BLOCK_SIZE: tl.constexpr
):
    """One program computes the softmax of one whole row, read once and written once.

    The row is loaded into a block of BLOCK_SIZE >= n_cols values; the columns beyond n_cols
    are filled with -inf, so that they count for nothing in the maximum and give exp = 0.
    The maximum is subtracted before the exponential (stable softmax); the computation is
    done in float32, whatever the input type.
    """
    row = tl.program_id(axis=0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(in_ptr + row * in_row_stride + cols, mask=mask, other=-float("inf"))
    x = x.to(tl.float32)
    x = x - tl.max(x, axis=0)
    numerator = tl.exp(x)
    denominator = tl.sum(numerator, axis=0)
    out = numerator / denominator
    tl.store(out_ptr + row * out_row_stride + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


def _check_rows(x: torch.Tensor) -> None:
    if x.ndim != 2:
        raise ValueError(f"x must be a 2D tensor (rows, columns), got shape {tuple(x.shape)}")
    if x.shape[1] > 1 and x.stride(1) != 1:
        raise ValueError("the columns of each row must be contiguous (x.stride(1) == 1)")


def softmax(x: torch.Tensor) -> torch.Tensor:
    """Softmax over the last axis of a 2D tensor, one program per row (``softmax_kernel``).

    Args:
        x: shape (rows, n_cols); each row contiguous (``x.stride(1) == 1``), but the rows may
            be spaced out (``x.stride(0) >= n_cols``, for example a slice ``y[:, :n]``);
            ``n_cols <= MAX_FUSED_COLS``.

    Returns:
        A new contiguous tensor of the same shape and dtype, equal to ``torch.softmax(x, -1)``.
        The block size is the smallest power of 2 >= n_cols. An empty x (no row, or no column)
        gives an empty result, without launching the kernel.

    Raises:
        ValueError: if x is not 2D, if its rows are not contiguous, or if n_cols is larger
            than MAX_FUSED_COLS.
    """
    _check_rows(x)
    n_rows, n_cols = x.shape
    if n_cols > MAX_FUSED_COLS:
        raise ValueError(f"n_cols = {n_cols} > {MAX_FUSED_COLS}: use online_softmax")
    out = torch.empty((n_rows, n_cols), dtype=x.dtype, device=x.device)
    if n_rows == 0 or n_cols == 0:
        return out
    block = triton.next_power_of_2(n_cols)
    softmax_kernel[(n_rows,)](out, x, x.stride(0), out.stride(0), n_cols, BLOCK_SIZE=block)
    return out


@triton.jit
def online_softmax_kernel(
    out_ptr, in_ptr, in_row_stride, out_row_stride, n_cols, BLOCK_SIZE: tl.constexpr
):
    """One program computes the softmax of one row, reading it tile by tile (BLOCK_SIZE values).

    First pass: a running maximum ``m`` and a running sum ``d`` of ``exp(x - m)``. When a tile
    raises the maximum from m to m_new, the sum so far is rescaled by ``exp(m - m_new)``:
    ``d = d * exp(m - m_new) + sum(exp(tile - m_new))``. Second pass: each tile is read again
    and ``exp(x - m) / d`` is written. The row never needs to fit in one block: the trick of
    FlashAttention, here for a single softmax.
    """
    row = tl.program_id(axis=0)
    row_in = in_ptr + row * in_row_stride
    row_out = out_ptr + row * out_row_stride
    m = -float("inf")  # a float32 scalar for Triton
    d = 0.0
    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        x = tl.load(row_in + cols, mask=cols < n_cols, other=-float("inf")).to(tl.float32)
        m_new = tl.maximum(m, tl.max(x, axis=0))
        d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new
    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        x = tl.load(row_in + cols, mask=mask, other=-float("inf")).to(tl.float32)
        out = tl.exp(x - m) / d
        tl.store(row_out + cols, out.to(out_ptr.dtype.element_ty), mask=mask)


def online_softmax(x: torch.Tensor, block_size: int = 1024) -> torch.Tensor:
    """Softmax over the last axis of a 2D tensor, the rows read by tiles of ``block_size``.

    Args:
        x: shape (rows, n_cols), each row contiguous; any n_cols.
        block_size: values per tile, a power of 2.

    Returns:
        A new contiguous tensor equal to ``torch.softmax(x, -1)``. Each row is read twice and
        written once, whatever its length. An empty x gives an empty result, without launching
        the kernel.

    Raises:
        ValueError: if x is not 2D, if its rows are not contiguous, or if block_size is not a
            power of 2.
    """
    _check_rows(x)
    if block_size < 1 or block_size & (block_size - 1):
        raise ValueError(f"block_size must be a power of 2, got {block_size}")
    n_rows, n_cols = x.shape
    out = torch.empty((n_rows, n_cols), dtype=x.dtype, device=x.device)
    if n_rows == 0 or n_cols == 0:
        return out
    online_softmax_kernel[(n_rows,)](
        out, x, x.stride(0), out.stride(0), n_cols, BLOCK_SIZE=block_size
    )
    return out
