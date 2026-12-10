"""P19 lab, steps C and F · What fusion saves: eager PyTorch against torch.compile.

    python fusion.py --bound             # which operations are limited by memory, here?
    python fusion.py                     # timings on this machine (CPU, or the GPU if any)
    python fusion.py --show-code bias_gelu   # the code that torch.compile generated
    python fusion.py --rows 1024 --cols 4096 --dtype float16   # other sizes (float16: GPU)

Two memory-bound functions of a 2D tensor x (rows, cols):

* ``bias_gelu``: ``F.gelu(x + bias, approximate="tanh")``, two operations in eager PyTorch;
* ``softmax_naive``: the softmax written with five operations (max, subtract, exp, sum,
  divide), next to ``torch.softmax``, one operation of PyTorch.

Each is timed eager (one kernel per operation, each one reading and writing memory) and
compiled by ``torch.compile`` (TorchInductor fuses the operations into one kernel: C++ with
OpenMP on a CPU, Triton on a GPU). The "useful" bandwidth counts the bytes that any version
must move, x read once and the result written once, divided by the time.

``--bound`` first times four single operations (copy, x + 1, exp, GELU) on a small tensor, which
stays in the caches of the processor, then on a large one, which must come from memory. An
operation limited by memory is much slower per value on the large tensor; an operation limited
by computation costs the same per value at both sizes.
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F


def bias_gelu(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return F.gelu(x + bias, approximate="tanh")


def softmax_naive(x: torch.Tensor) -> torch.Tensor:
    m = x.amax(dim=-1, keepdim=True)
    e = torch.exp(x - m)
    return e / e.sum(dim=-1, keepdim=True)


def softmax_torch(x: torch.Tensor) -> torch.Tensor:
    return torch.softmax(x, dim=-1)


FUNCTIONS = {"bias_gelu": bias_gelu, "softmax_naive": softmax_naive, "softmax": softmax_torch}


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def median_ms(fn, device: torch.device, repeat: int = 20, best: bool = False) -> float:
    for _ in range(3):  # warm-up: caches, memory pools, first compilation
        fn()
    times = []
    for _ in range(repeat):
        synchronize(device)
        start = time.perf_counter()
        fn()
        synchronize(device)
        times.append(time.perf_counter() - start)
    return (min(times) if best else sorted(times)[len(times) // 2]) * 1e3


def bound_table(device: torch.device) -> None:
    """Nanoseconds per value of four operations, in cache (small) and from memory (large).

    The best of many runs: on a shared machine, another program can slow a run down, never
    speed it up.
    """
    sizes = (2**16, 2**26) if device.type == "cpu" else (2**20, 2**26)
    print(f"{'operation':10s}" + "".join(f" {f'n = 2**{n.bit_length() - 1}':>22s}" for n in sizes))
    print(f"{'':10s}" + " {:>22s}".format("ns/value  GB/s") * len(sizes))
    for name in ("copy", "x + 1", "exp", "gelu"):
        cells = []
        for n in sizes:
            x = torch.randn(n, device=device)
            out = torch.empty_like(x)
            fn = {
                "copy": lambda x=x, out=out: out.copy_(x),
                "x + 1": lambda x=x, out=out: torch.add(x, 1.0, out=out),
                "exp": lambda x=x, out=out: torch.exp(x, out=out),
                "gelu": lambda x=x, out=out: torch.ops.aten.gelu.out(
                    x, approximate="tanh", out=out
                ),
            }[name]
            ms = median_ms(fn, device, repeat=200 if n < 2**20 else 20, best=True)
            cells.append(f"{ms * 1e6 / n:8.2f} {8 * n / ms / 1e6:7.1f}")  # read 4 B, write 4 B
        print(f"{name:10s}" + "".join(f" {cell:>22s}" for cell in cells))


def generated_code(name: str, x: torch.Tensor, bias: torch.Tensor) -> str:
    """The source that TorchInductor wrote for one function (Python + C++ or Triton)."""
    from torch._inductor.utils import run_and_get_code  # noqa: PLC0415 (a debugging helper)

    torch._dynamo.reset()
    compiled = torch.compile(FUNCTIONS[name])
    args = (x, bias) if name == "bias_gelu" else (x,)
    _, sources = run_and_get_code(compiled, *args)
    return "\n".join(sources)


def kernel_part(source: str) -> str:
    """Keep the kernel(s): the C++ of ``cpp_fused_*`` or the Triton functions ``triton_*``."""
    lines = source.splitlines()
    keep, inside = [], False
    for line in lines:
        starts = ("cpp_fused_" in line and "async_compile.cpp" in line) or (
            line.startswith("def triton_")
        )
        if starts:
            inside = True
        elif inside and (line.startswith("''',") or line.startswith("''')")):
            keep.append(line)
            keep.append("")
            inside = False
            continue
        if inside:
            keep.append(line)
    return "\n".join(keep) if keep else source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--cols", type=int, default=4096)
    parser.add_argument("--dtype", choices=["float32", "float16"], default="float32")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--show-code", choices=list(FUNCTIONS), help="print the generated code")
    parser.add_argument("--bound", action="store_true", help="memory or computation, per operation")
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(0)
    name = torch.cuda.get_device_name() if device.type == "cuda" else "CPU"
    threads = torch.get_num_threads()
    if args.bound:
        print(f"torch {torch.__version__}, {name} ({threads} CPU threads), float32")
        bound_table(device)
        return
    x = torch.randn(args.rows, args.cols, device=device, dtype=dtype)
    bias = torch.randn(args.cols, device=device, dtype=dtype)
    print(f"torch {torch.__version__}, {name} ({threads} CPU threads), x {tuple(x.shape)} {dtype}")

    if args.show_code:
        print(kernel_part(generated_code(args.show_code, x, bias)))
        return

    useful = 2 * x.numel() * x.element_size()  # x read once, the result written once
    print(f"useful traffic: {useful / 1e6:.0f} MB per call\n")
    print(f"{'function':14s} {'eager (ms)':>10s} {'compiled (ms)':>13s} {'speed-up':>8s}"
          f" {'useful GB/s eager':>17s} {'compiled':>8s}")  # fmt: skip
    for fname, fn in FUNCTIONS.items():
        fargs = (x, bias) if fname == "bias_gelu" else (x,)
        torch._dynamo.reset()
        compiled = torch.compile(fn)
        start = time.perf_counter()
        result = compiled(*fargs)
        synchronize(device)
        compile_s = time.perf_counter() - start
        gap = float((result.float() - fn(*fargs).float()).abs().max())
        eager_ms = median_ms(lambda f=fn, a=fargs: f(*a), device)
        compiled_ms = median_ms(lambda f=compiled, a=fargs: f(*a), device)
        print(
            f"{fname:14s} {eager_ms:10.2f} {compiled_ms:13.2f} {eager_ms / compiled_ms:7.1f}x"
            f" {useful / eager_ms / 1e6:17.1f} {useful / compiled_ms / 1e6:8.1f}"
            f"   (compiled in {compile_s:.0f} s, max gap {gap:.1e})"
        )


if __name__ == "__main__":
    main()
