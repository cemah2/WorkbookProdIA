"""P19.5 · Element-wise kernels in Triton: an addition, then a fused bias + GELU.

Reference solution.

Without a GPU, Triton's interpreter (``TRITON_INTERPRET=1``, set below) runs the kernels on
the CPU with NumPy, one program after the other: exact, but far too slow to measure anything.
It is made for tests and debugging; on a GPU, the same code is compiled.
"""

from __future__ import annotations

import os

import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")  # no GPU: run the kernels on the CPU

import triton  # noqa: E402
import triton.language as tl  # noqa: E402

# sqrt(2 / pi), for the tanh approximation of GELU. A global read by a kernel must be a
# tl.constexpr: the compiler copies its value into the kernel.
SQRT_2_OVER_PI = tl.constexpr(0.7978845608028654)


@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """One program adds one block of BLOCK_SIZE consecutive elements: out = x + y.

    Program ``pid`` handles the elements ``pid * BLOCK_SIZE`` to ``pid * BLOCK_SIZE +
    BLOCK_SIZE - 1``. The last block may stick out of the tensor: a mask keeps every load and
    store inside the ``n_elements`` elements.
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def _check_block_size(block_size: int) -> None:
    if block_size < 1 or block_size & (block_size - 1):
        raise ValueError(f"block_size must be a power of 2, got {block_size}")


def add(x: torch.Tensor, y: torch.Tensor, block_size: int = 1024) -> torch.Tensor:
    """x + y computed by ``add_kernel``, one program per block of ``block_size`` elements.

    Args:
        x, y: tensors of the same shape, dtype and device, contiguous in memory (the kernel
            walks through memory with flat offsets).
        block_size: elements per program, a power of 2 (``tl.arange`` needs one).

    Returns:
        A new tensor, like x, equal to x + y. The grid has ``ceil(n / block_size)`` programs.

    Raises:
        ValueError: if the shapes, dtypes or devices differ, if x or y is not contiguous, or if
            block_size is not a power of 2.
    """
    if x.shape != y.shape or x.dtype != y.dtype or x.device != y.device:
        raise ValueError("x and y must have the same shape, dtype and device")
    if not (x.is_contiguous() and y.is_contiguous()):
        raise ValueError("x and y must be contiguous (call .contiguous() first)")
    _check_block_size(block_size)
    out = torch.empty_like(x)
    n = x.numel()
    if n == 0:
        return out
    grid = (triton.cdiv(n, block_size),)
    add_kernel[grid](x, y, out, n, BLOCK_SIZE=block_size)
    return out


@triton.jit
def bias_gelu_kernel(x_ptr, bias_ptr, out_ptr, n_elements, n_cols, BLOCK_SIZE: tl.constexpr):
    """One program computes GELU(x + bias) on one block of the flattened (rows, n_cols) input.

    Element ``i`` of the flattened input is in column ``i % n_cols``: it receives
    ``bias[i % n_cols]``. The sum ``z = x + bias`` is computed in float32 and never written to
    memory (that is the fusion). GELU uses the tanh approximation of ``F.gelu(z,
    approximate="tanh")``::

        GELU(z) = 0.5 * z * (1 + tanh(sqrt(2 / pi) * (z + 0.044715 * z**3)))

    Triton has no tanh for blocks: use ``tanh(u) = 2 * sigmoid(2u) - 1`` (``tl.sigmoid``).
    The result is converted to the type of the output before it is stored.
    """
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    b = tl.load(bias_ptr + offsets % n_cols, mask=mask).to(tl.float32)
    z = x + b
    inner = SQRT_2_OVER_PI * (z + 0.044715 * z * z * z)
    tanh = 2.0 * tl.sigmoid(2.0 * inner) - 1.0
    out = 0.5 * z * (1.0 + tanh)
    tl.store(out_ptr + offsets, out.to(out_ptr.dtype.element_ty), mask=mask)


def bias_gelu(x: torch.Tensor, bias: torch.Tensor, block_size: int = 1024) -> torch.Tensor:
    """GELU(x + bias) in one pass: ``F.gelu(x + bias, approximate="tanh")``, fused.

    Args:
        x: shape (..., N), contiguous; float32, float16 or bfloat16.
        bias: shape (N,), same dtype and device as x, contiguous.
        block_size: elements per program, a power of 2.

    Returns:
        A new tensor like x. Eager PyTorch reads x, writes x + bias, reads it again and writes
        the result; the kernel reads x once and writes once (bias is small and stays in cache).

    Raises:
        ValueError: if bias does not have shape (N,), if the dtypes or devices differ, if a
            tensor is not contiguous, or if block_size is not a power of 2.
    """
    if x.ndim < 1 or bias.shape != (x.shape[-1],):
        raise ValueError(f"bias must have shape ({x.shape[-1] if x.ndim else '?'},)")
    if x.dtype != bias.dtype or x.device != bias.device:
        raise ValueError("x and bias must have the same dtype and device")
    if not (x.is_contiguous() and bias.is_contiguous()):
        raise ValueError("x and bias must be contiguous")
    _check_block_size(block_size)
    out = torch.empty_like(x)
    n = x.numel()
    if n == 0:
        return out
    grid = (triton.cdiv(n, block_size),)
    bias_gelu_kernel[grid](x, bias, out, n, x.shape[-1], BLOCK_SIZE=block_size)
    return out
