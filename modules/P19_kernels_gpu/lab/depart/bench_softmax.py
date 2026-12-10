"""P19 lab, step F · 🔮 P19.8: YOUR fused softmax against PyTorch, on a T4 (Kaggle).

    python bench_softmax.py                    # float32, rows of 256 to 16,384 values
    python bench_softmax.py --dtype float16
    python bench_softmax.py --smoke            # without a GPU: checks only, tiny sizes

Six ways to compute the softmax of each row of x (4,096 rows):

* ``naive``: five PyTorch operations (max, subtract, exp, sum, divide), each one a kernel
  that reads and writes the whole tensor;
* ``compiled``: the same five operations through ``torch.compile`` (one fused Triton kernel);
* ``torch``: ``torch.softmax``, a hand-written CUDA kernel of PyTorch;
* ``fused``: YOUR ``softmax`` (P19.6): one program per row, the row kept in registers;
* ``fused_w``: YOUR ``softmax_kernel``, launched with more warps for long rows (8 from 2,048
  columns, 16 from 8,192): fewer values per thread, so fewer registers;
* ``online``: YOUR ``online_softmax`` (P19.6): the row read tile by tile, twice.

Timings come from ``triton.testing.do_bench`` (median of many runs; the L2 cache is emptied
before each run, so that the data really comes from the GPU memory). The useful bandwidth
counts x read once and the result written once, divided by the time; the T4 peaks at 320 GB/s.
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
from softmax import online_softmax, softmax, softmax_kernel  # noqa: E402 (YOUR kata P19.6)

T4_PEAK_GBPS = 320.0


def naive(x: torch.Tensor) -> torch.Tensor:
    m = x.amax(dim=-1, keepdim=True)
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)


def softmax_more_warps(x: torch.Tensor) -> torch.Tensor:
    """YOUR softmax_kernel, with 4, 8 or 16 warps per program depending on the row length."""
    n_rows, n_cols = x.shape
    out = torch.empty_like(x)
    block = triton.next_power_of_2(n_cols)
    warps = 16 if block >= 8192 else 8 if block >= 2048 else 4
    softmax_kernel[(n_rows,)](
        out, x, x.stride(0), out.stride(0), n_cols, BLOCK_SIZE=block, num_warps=warps
    )
    return out


def main() -> None:  # noqa: PLR0912 (a long but flat script)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--cols", type=int, nargs="+", default=[256, 1024, 4096, 16384])
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    parser.add_argument("--smoke", action="store_true", help="tiny sizes, checks, no timing")
    args = parser.parse_args()

    gpu = torch.cuda.is_available()
    if not gpu and not args.smoke:
        sys.exit(
            "no GPU: run it on Kaggle, or add --smoke to check the script with the interpreter"
        )
    if args.smoke:
        args.rows, args.cols = 8, [64, 300]
    device = "cuda" if gpu else "cpu"
    dtype = getattr(torch, args.dtype)
    where = torch.cuda.get_device_name() if gpu else "CPU, Triton's interpreter"
    print(f"torch {torch.__version__}, triton {triton.__version__}, {where}, {args.dtype}")

    compiled = torch.compile(naive) if gpu else naive  # on a CPU, torch.compile writes C++
    methods = {
        "naive": naive,
        "compiled": compiled,
        "torch": lambda x: torch.softmax(x, dim=-1),
        "fused": softmax,
        "fused_w": softmax_more_warps,
        "online": lambda x: online_softmax(x, block_size=1024 if gpu else 64),
    }
    times: dict[int, dict[str, str | float]] = {}
    for cols in args.cols:
        torch.manual_seed(cols)
        x = torch.randn(args.rows, cols, device=device, dtype=dtype)
        want = torch.softmax(x.float(), dim=-1)
        times[cols] = {}
        for name, fn in methods.items():
            if name.startswith("fused") and cols > 65536:
                times[cols][name] = "too wide"
                continue
            gap = float((fn(x).float() - want).abs().max())
            if gap > (1e-3 if dtype == torch.float16 else 1e-5):
                times[cols][name] = f"WRONG {gap:.0e}"
            elif not gpu:
                times[cols][name] = "ok"
            else:
                times[cols][name] = triton.testing.do_bench(
                    lambda f=fn, x=x: f(x), return_mode="median"
                )

    element = torch.finfo(dtype).bits // 8
    tables = [("time (microseconds)", "us"), ("useful bandwidth (GB/s)", "GB/s")]
    for title, unit in tables if gpu else [("checks against torch.softmax", "")]:
        print(f"\n{title}\n{'cols':>6s} {'MB':>6s}" + "".join(f" {n:>9s}" for n in methods))
        for cols, row in times.items():
            useful = 2 * args.rows * cols * element  # x read once, the result written once
            cells = []
            for name in methods:
                value = row[name]
                if isinstance(value, str):
                    cells.append(value[:9])
                elif unit == "us":
                    cells.append(f"{value * 1e3:9.0f}")
                else:
                    cells.append(f"{useful / value / 1e6:9.0f}")
            print(f"{cols:6d} {useful / 1e6:6.1f}" + "".join(f" {c:>9s}" for c in cells))
    if gpu:
        print(f"\nT4 peak bandwidth: {T4_PEAK_GBPS:.0f} GB/s (NVIDIA's data sheet)")
    else:
        print("\n(smoke test: the interpreter is far too slow to time anything)")


if __name__ == "__main__":
    main()
