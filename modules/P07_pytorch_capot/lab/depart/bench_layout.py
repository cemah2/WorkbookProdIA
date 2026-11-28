"""What memory layout costs: contiguous or not (P07 lab, step C).

Run:  python bench_layout.py            # n = 4096 (64 MiB per matrix, about 20 s)
      python bench_layout.py --n 2048   # smaller and faster
Each time is the median of several runs, in milliseconds.
"""

import argparse
import time
from collections.abc import Callable

import torch


def median_ms(fn: Callable[[], object], repeat: int = 15, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return sorted(times)[len(times) // 2] * 1e3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=4096, help="size of the n x n matrices")
    args = parser.parse_args()
    n = args.n
    torch.manual_seed(0)
    x = torch.randn(n, n)
    xt = x.t()  # a view: same storage, strides (1, n)
    out = torch.empty_like(x)  # a result allocated once, reused by the "out=" lines
    a, b = torch.randn(n // 2, n // 2), torch.randn(n // 2, n // 2)
    print(
        f"torch {torch.__version__}, {torch.get_num_threads()} threads, n = {n} "
        f"({x.nelement() * x.element_size() / 2**20:.0f} MiB per matrix)\n"
    )
    rows = [
        ("x + x            (both contiguous)", lambda: x + x),
        ("x + x.t()        (two layouts mixed)", lambda: x + xt),
        ("same, out=: x + x  (no allocation)", lambda: torch.add(x, x, out=out)),
        ("same, out=: x + x.t()", lambda: torch.add(x, xt, out=out)),
        ("x.clone()        (contiguous copy)", x.clone),
        ("x.t().contiguous() (transposing copy)", xt.contiguous),
        ("x.contiguous()   (already contiguous)", x.contiguous),
        ("x.sum(dim=1)     (along the rows)", lambda: x.sum(dim=1)),
        ("x.sum(dim=0)     (across the rows)", lambda: x.sum(dim=0)),
        (f"a @ b            ({n // 2} x {n // 2})", lambda: a @ b),
        ("a @ b.t()        (transposed operand)", lambda: a @ b.t()),
    ]
    for label, fn in rows:
        ms = median_ms(fn)
        shown = f"{ms:9.3f} ms" if ms >= 0.01 else f"{ms * 1000:9.3f} µs"
        print(f"{label:<40} {shown}")


if __name__ == "__main__":
    main()
