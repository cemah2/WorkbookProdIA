"""P01 lab: how fast is a matrix product on this (virtual) machine?

    python bench_matmul.py

Prints the BLAS kernel chosen by NumPy (it depends on the instructions the CPU exposes),
the number of threads, the best time over 5 runs and the speed in GFLOP/s
(billions of floating-point operations per second).
"""

import time

import numpy as np
from threadpoolctl import threadpool_info

N = 2000  # two N x N matrices of float64: 32 MB each

rng = np.random.default_rng(0)
a = rng.standard_normal((N, N))
b = rng.standard_normal((N, N))

a @ b  # warm-up: the first call pays one-off costs (memory, thread start-up)
best = float("inf")
for _ in range(5):
    start = time.perf_counter()
    a @ b
    best = min(best, time.perf_counter() - start)

blas = next(d for d in threadpool_info() if d["user_api"] == "blas")
gflops = 2 * N**3 / best / 1e9  # a matrix product of size N costs about 2 N^3 operations
print(
    f"kernel={blas.get('architecture', '?')}  threads={blas['num_threads']}  "
    f"best time={best:.3f} s  speed={gflops:.1f} GFLOP/s"
)
