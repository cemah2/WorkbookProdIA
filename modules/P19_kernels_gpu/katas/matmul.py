"""P19.7 · The tiled matrix product in Triton, and what tiling saves in memory traffic.

Kata: replace each ``raise NotImplementedError`` with your code.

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
    raise NotImplementedError("P19.7")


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
    raise NotImplementedError("P19.7")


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
    raise NotImplementedError("P19.7")
