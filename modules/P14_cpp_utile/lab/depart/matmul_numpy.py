"""The same product in NumPy, on one thread like the C++ program (P14 lab, step E).

    python matmul_numpy.py          # n = 512
    python matmul_numpy.py 256

NumPy hands ``a @ b`` to its BLAS library (OpenBLAS, written in C and assembly);
threadpoolctl limits that library to one thread for a fair comparison with matmul_bench.
"""

import statistics
import sys
import time

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    rng = np.random.default_rng(0)
    a = rng.uniform(-1, 1, (n, n)).astype(np.float32)
    b = rng.uniform(-1, 1, (n, n)).astype(np.float32)
    with threadpool_limits(limits=1):
        a @ b  # warm-up
        times = []
        for _ in range(9):
            start = time.perf_counter()
            a @ b
            times.append((time.perf_counter() - start) * 1000)
    ms = statistics.median(times)
    blas = threadpool_info()[0]
    print(f"n = {n}, float32, 1 thread, {blas['internal_api']} {blas['version']}")
    print(f"NumPy    : {ms:.3g} ms ({2 * n**3 / ms / 1e6:.3g} GFLOP/s)")


if __name__ == "__main__":
    main()
