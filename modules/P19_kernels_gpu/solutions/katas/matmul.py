"""P19.7 · The tiled matrix product in Triton, and what tiling saves in memory traffic.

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


@triton.jit
def matmul_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """One program computes one BLOCK_M x BLOCK_N tile of C = A @ B.

    Program (pid_m, pid_n) owns the rows ``pid_m * BLOCK_M + [0, BLOCK_M)`` and the columns
    ``pid_n * BLOCK_N + [0, BLOCK_N)`` of C. It walks along K by steps of BLOCK_K: at each step
    it loads a BLOCK_M x BLOCK_K tile of A and a BLOCK_K x BLOCK_N tile of B, and adds their
    product (``tl.dot``) to a float32 accumulator kept in registers. Masks fill the parts of
    the tiles outside the matrices with zeros, which add nothing to the sum. At the end, the
    tile is converted to the type of C and stored once.
    """
    pid_m = tl.program_id(axis=0)
    pid_n = tl.program_id(axis=1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + ks
        a = tl.load(
            a_ptr + rows[:, None] * stride_am + k[None, :] * stride_ak,
            mask=(rows[:, None] < M) & (k[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            b_ptr + k[:, None] * stride_bk + cols[None, :] * stride_bn,
            mask=(k[:, None] < K) & (cols[None, :] < N),
            other=0.0,
        )
        acc += tl.dot(a, b)
    c = acc.to(c_ptr.dtype.element_ty)
    tl.store(
        c_ptr + rows[:, None] * stride_cm + cols[None, :] * stride_cn,
        c,
        mask=(rows[:, None] < M) & (cols[None, :] < N),
    )


def matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    block_m: int = 32,
    block_n: int = 32,
    block_k: int = 32,
) -> torch.Tensor:
    """C = A @ B by ``matmul_kernel``, on a 2D grid of tiles of C.

    Args:
        a: shape (M, K); b: shape (K, N); same dtype (float32 or float16) and device. Any
            strides: the kernel receives them (a transposed view works without a copy).
        block_m, block_n, block_k: tile sizes, powers of 2, each at least 16 (``tl.dot`` works
            on tiles of at least 16 x 16).

    Returns:
        A new contiguous (M, N) tensor of a's dtype; the sums are accumulated in float32.
        The grid has ``ceil(M / block_m) x ceil(N / block_n)`` programs.

    Raises:
        ValueError: if a or b is not 2D, if the inner dimensions differ, if the dtypes or
            devices differ, or if a tile size is not a power of 2 at least 16.
    """
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"expected (M, K) @ (K, N), got {tuple(a.shape)} @ {tuple(b.shape)}")
    if a.dtype != b.dtype or a.device != b.device:
        raise ValueError("a and b must have the same dtype and device")
    for name, size in (("block_m", block_m), ("block_n", block_n), ("block_k", block_k)):
        if size < 16 or size & (size - 1):
            raise ValueError(f"{name} must be a power of 2 >= 16, got {size}")
    m, k = a.shape
    n = b.shape[1]
    c = torch.empty((m, n), dtype=a.dtype, device=a.device)
    if m == 0 or n == 0:
        return c
    if k == 0:
        return c.zero_()
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    matmul_kernel[grid](
        a, b, c, m, n, k,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
    )  # fmt: skip
    return c


def tiled_traffic(
    m: int, n: int, k: int, block_m: int, block_n: int, bytes_per_element: int = 4
) -> tuple[int, float]:
    """Memory traffic and arithmetic intensity of the tiled product (no cache between programs).

    C = A @ B with A of shape (m, k), B of shape (k, n), C of shape (m, n). There are
    ``ceil(m / block_m)`` rows of tiles of C and ``ceil(n / block_n)`` columns of tiles. Each
    program reads the rows of A that its tile needs (all k columns) and the columns of B that
    it needs (all k rows), then writes its tile of C once. So every value of A is read
    ``ceil(n / block_n)`` times (once per column of tiles), every value of B
    ``ceil(m / block_m)`` times, and C is written once. Only values inside the matrices count:
    the masked part of a tile that sticks out is not read.

    Returns:
        ``(bytes, intensity)``: the bytes read and written,
        ``bytes_per_element * (ceil(n/block_n) * m * k + ceil(m/block_m) * k * n + m * n)``,
        and the arithmetic intensity ``2 * m * n * k / bytes`` in FLOP per byte (P09 §6).

    Raises:
        ValueError: if a size is not positive.
    """
    if min(m, n, k, block_m, block_n, bytes_per_element) < 1:
        raise ValueError("all sizes must be positive")
    tiles_m = -(-m // block_m)
    tiles_n = -(-n // block_n)
    traffic = bytes_per_element * (tiles_n * m * k + tiles_m * k * n + m * n)
    return traffic, 2 * m * n * k / traffic
