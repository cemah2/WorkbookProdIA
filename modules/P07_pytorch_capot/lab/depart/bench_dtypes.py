"""Numeric types on YOUR processor: memory, precision, speed (P07 lab, step D).

Run:  python bench_dtypes.py            # n = 1024 (about 10 s, more if float16 is emulated)
"""

import argparse
import time
from pathlib import Path

import torch

DTYPES = [torch.float64, torch.float32, torch.bfloat16, torch.float16]


def cpu_flags() -> set[str]:
    """Provided: the instruction sets announced by the processor (Linux only)."""
    try:
        text = Path("/proc/cpuinfo").read_text()
    except OSError:
        return set()
    for line in text.splitlines():
        if line.startswith("flags"):
            return set(line.split(":", 1)[1].split())
    return set()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=1024, help="size of the n x n matrices")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    n = args.n
    flags = cpu_flags()
    wanted = ["avx2", "avx512f", "avx512_vnni", "avx512_bf16", "amx_bf16", "avx512_fp16"]
    print(
        f"torch {torch.__version__}, {torch.get_num_threads()} threads, "
        f"capability: {torch.backends.cpu.get_cpu_capability()}"
    )
    print("instruction sets: " + ", ".join(f"{f}={'yes' if f in flags else 'no'}" for f in wanted))
    print()
    torch.manual_seed(0)
    a64, b64 = torch.randn(n, n, dtype=torch.float64), torch.randn(n, n, dtype=torch.float64)
    reference = a64 @ b64
    print(
        f"{'dtype':<16}{'bytes/elem':>10}{'matrix':>10}{'time (ms)':>12}{'GFLOP/s':>10}"
        f"{'rel. error':>12}"
    )
    for dtype in DTYPES:
        a, b = a64.to(dtype), b64.to(dtype)
        a @ b  # warm-up
        times = []
        for _ in range(args.repeat):
            start = time.perf_counter()
            result = a @ b
            times.append(time.perf_counter() - start)
        best = min(times)
        error = ((result.double() - reference).abs().max() / reference.abs().max()).item()
        size_mib = a.nelement() * a.element_size() / 2**20
        print(
            f"{str(dtype):<16}{a.element_size():>10}{size_mib:>8.1f} M{best * 1e3:>12.1f}"
            f"{2 * n**3 / best / 1e9:>10.1f}{error:>12.1e}"
        )
    print("\nAdding 0.1 ten thousand times, one addition at a time (exact result: 1000):")
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        total = torch.tensor(0.0, dtype=dtype)
        step = torch.tensor(0.1, dtype=dtype)
        for _ in range(10_000):
            total = total + step
        print(f"  {str(dtype):<16} {total.item():g}")


if __name__ == "__main__":
    main()
