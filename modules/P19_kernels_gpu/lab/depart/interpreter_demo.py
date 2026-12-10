"""P19 lab, step B · Triton's interpreter: who computes what, what a mask does, and its speed.

    python interpreter_demo.py

Everything runs on the CPU: the script sets ``TRITON_INTERPRET=1`` before importing Triton,
so the kernels are run by the interpreter, in Python, one program after the other. Part 3
uses YOUR kata ``add`` (P19.5), imported from ``../katas`` or from this folder.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ["TRITON_INTERPRET"] = "1"  # before importing Triton: interpret, never compile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "katas"))

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402


@triton.jit
def who_kernel(out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Each program writes its own number (its program_id) into the elements of its block."""
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    # A plain print works in the interpreter only (compiled, use tl.device_print).
    print(f"  program {pid}: offsets {offsets}, mask {mask}")
    tl.store(out_ptr + offsets, pid, mask=mask)


@triton.jit
def masked_load_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """One program loads a whole block from a shorter tensor: ``other`` fills the masked places."""
    offsets = tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offsets, mask=offsets < n_elements, other=-1.0)
    tl.store(out_ptr + offsets, x)  # out has BLOCK_SIZE places: no mask needed here


def median_time(fn, repeat: int) -> float:
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return sorted(times)[len(times) // 2]


def main() -> None:
    print(f"torch {torch.__version__}, triton {triton.__version__}, TRITON_INTERPRET=1\n")

    print("1. Who computes what: 10 elements, blocks of 4")
    n, block = 10, 4
    out = torch.full((n,), -1, dtype=torch.int32)
    grid = (triton.cdiv(n, block),)
    print(f"  grid = (cdiv({n}, {block}),) = {grid}")
    who_kernel[grid](out, n, BLOCK_SIZE=block)
    print(f"  out = {out.tolist()}\n")

    print("2. A masked load: 3 values, a block of 8")
    x = torch.tensor([10.0, 20.0, 30.0])
    out = torch.zeros(8)
    masked_load_kernel[(1,)](x, out, 3, BLOCK_SIZE=8)
    print(f"  out = {out.tolist()}\n")

    print("3. Speed: YOUR add (P19.5) on 2**20 float32 values, interpreted")
    from elementwise import add  # noqa: PLC0415 (your kata, imported once the demo has started)

    torch.manual_seed(0)
    x = torch.randn(2**20)
    y = torch.randn(2**20)
    torch_s = median_time(lambda: x + y, 20)
    print(f"  torch x + y : {torch_s * 1e3:8.2f} ms")
    for block in (64, 1024, 16384):
        if not torch.equal(add(x, y, block_size=block), x + y):
            print(f"  block_size={block}: add(x, y) differs from x + y: fix P19.5 first")
            return
        seconds = median_time(lambda b=block: add(x, y, block_size=b), 3)
        programs = triton.cdiv(x.numel(), block)
        print(
            f"  add, block_size={block:5d} : {programs:5d} programs, {seconds * 1e3:8.1f} ms, "
            f"{seconds / torch_s:6.0f} x torch"
        )


if __name__ == "__main__":
    main()
