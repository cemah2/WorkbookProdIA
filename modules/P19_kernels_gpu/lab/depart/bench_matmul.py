"""P19 lab, step F · YOUR tiled matrix product against cuBLAS, on a T4 (Kaggle).

    python bench_matmul.py                     # float16, 1024 to 4096
    python bench_matmul.py --dtype float32
    python bench_matmul.py --smoke             # without a GPU: checks only, tiny sizes

For square matrices of size n, it times ``torch.matmul`` (which calls cuBLAS, NVIDIA's
library of linear algebra) and YOUR ``matmul_kernel`` (P19.7) with several tile sizes and
numbers of warps per program, then prints the TFLOPS (``2 n^3`` operations divided by the
time). The T4 peaks at 65 TFLOPS in float16 with its Tensor Cores (8.1 in float32).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")  # --smoke without a GPU: the interpreter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "katas"))

import triton  # noqa: E402
from matmul import matmul_kernel  # noqa: E402 (YOUR kata P19.7)

PEAK_TFLOPS = {"float16": 65.0, "float32": 8.1}  # T4 data sheet
CONFIGS = [  # (BLOCK_M, BLOCK_N, BLOCK_K, warps per program)
    (32, 32, 32, 4),
    (64, 64, 32, 4),
    (64, 64, 32, 8),
    (128, 64, 32, 4),
    (128, 128, 32, 8),
]


def launch(a, b, c, config) -> None:
    bm, bn, bk, warps = config
    m, k = a.shape
    n = b.shape[1]
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    matmul_kernel[grid](
        a, b, c, m, n, k,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=warps,
    )  # fmt: skip


def runner(a, b, c, config):
    """A function without arguments that computes C = A @ B: cuBLAS if config is None."""
    if config is None:
        return lambda: torch.matmul(a, b, out=c)
    return lambda: launch(a, b, c, config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--sizes", type=int, nargs="+", default=[1024, 2048, 4096])
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--smoke", action="store_true", help="tiny sizes, checks, no timing")
    args = parser.parse_args()

    gpu = torch.cuda.is_available()
    if not gpu and not args.smoke:
        sys.exit(
            "no GPU: run it on Kaggle, or add --smoke to check the script with the interpreter"
        )
    if args.smoke:
        args.sizes = [96]
    device = "cuda" if gpu else "cpu"
    dtype = getattr(torch, args.dtype)
    where = torch.cuda.get_device_name() if gpu else "CPU, Triton's interpreter"
    print(f"torch {torch.__version__}, triton {triton.__version__}, {where}, {args.dtype}")
    if gpu:
        print(f"peak of the T4 in {args.dtype}: {PEAK_TFLOPS[args.dtype]} TFLOPS\n")

    names = ["torch.matmul"] + [f"{bm}x{bn}x{bk},w{w}" for bm, bn, bk, w in CONFIGS]
    print(f"{'n':>6s}" + "".join(f" {name:>14s}" for name in names) + "   (TFLOPS)")
    for n in args.sizes:
        torch.manual_seed(n)
        a = torch.randn(n, n, device=device, dtype=dtype)
        b = torch.randn(n, n, device=device, dtype=dtype)
        want = a.float() @ b.float()
        scale = float(want.abs().max())
        cells = []
        for config in [None, *CONFIGS]:
            c = torch.empty(n, n, device=device, dtype=dtype)
            run = runner(a, b, c, config)
            run()
            gap = float((c.float() - want).abs().max()) / scale
            if gap > (1e-2 if dtype == torch.float16 else 1e-3):
                cells.append(f"WRONG {gap:.0e}")
            elif not gpu:
                cells.append("ok")
            else:
                ms = triton.testing.do_bench(run, return_mode="median")
                cells.append(f"{2 * n**3 / ms / 1e9:.1f}")
        print(f"{n:6d}" + "".join(f" {cell:>14s}" for cell in cells))
    if not gpu:
        print("\n(smoke test: the interpreter is far too slow to time anything)")


if __name__ == "__main__":
    main()
