"""P19 lab, step F · Compile the three CUDA kernels of ``cuda/``, run them, check them (GPU).

    python run_cuda.py              # on Kaggle: nvcc, a GPU

For each ``cuda/<name>.cu``: ``nvcc`` (NVIDIA's CUDA compiler) builds a shared library for the
GPU in use (``-arch=sm_75`` on a T4) and prints, through ``--ptxas-options=-v``, the registers
per thread and the shared memory per block. Python loads the library with ``ctypes`` (the
standard module that calls C functions), passes the addresses of PyTorch tensors to the
``launch_*`` functions, then compares the results with PyTorch and times them.

Without nvcc or without a GPU (your VM ``dev``), the script says so and stops.
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CUDA = HERE / "cuda"
BUILD = HERE / "build"


def find_nvcc() -> str | None:
    for candidate in (shutil.which("nvcc"), "/usr/local/cuda/bin/nvcc"):
        if candidate and Path(candidate).exists():
            return candidate
    return None


def build(nvcc: str, name: str, arch: str) -> ctypes.CDLL:
    BUILD.mkdir(exist_ok=True)
    library = BUILD / f"{name}.so"
    command = [nvcc, "-O3", f"-arch={arch}", "-shared", "-Xcompiler", "-fPIC",
               "--ptxas-options=-v", "-o", str(library), str(CUDA / f"{name}.cu")]  # fmt: skip
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        sys.exit(f"nvcc failed on {name}.cu:\n{result.stderr}")
    for line in result.stderr.splitlines():  # ptxas writes its report on stderr
        if "Used" in line:
            print(f"  ptxas: {line.split('info    :')[-1].strip()}")
    return ctypes.CDLL(str(library))


def ptr(tensor: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(tensor.data_ptr())


def time_ms(fn, repeat: int = 50) -> float:
    for _ in range(5):
        fn()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeat


def check(name: str, code: int, got: torch.Tensor, want: torch.Tensor, tol: float) -> None:
    torch.cuda.synchronize()
    if code != 0:
        sys.exit(f"  {name}: CUDA error {code} at launch")
    gap = float((got - want).abs().max())
    print(f"  {name}: max gap with PyTorch {gap:.2e} ({'OK' if gap <= tol else 'WRONG'})")


def main() -> None:
    nvcc = find_nvcc()
    if nvcc is None or not torch.cuda.is_available():
        sys.exit("run_cuda.py needs nvcc and a CUDA GPU: run it on Kaggle (lab, step F).")
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"
    version = subprocess.run([nvcc, "--version"], capture_output=True, text=True, check=True).stdout
    print(f"{torch.cuda.get_device_name()} ({arch}); nvcc {version.strip().splitlines()[-1]}\n")
    torch.manual_seed(0)
    c_int = ctypes.c_int

    print("vector_add.cu")
    lib = build(nvcc, "vector_add", arch)
    n = 1 << 24
    x, y = torch.randn(n, device="cuda"), torch.randn(n, device="cuda")
    out = torch.empty_like(x)
    check("vector_add", lib.launch_vector_add(ptr(x), ptr(y), ptr(out), c_int(n)), out, x + y, 0)
    ms = time_ms(lambda: lib.launch_vector_add(ptr(x), ptr(y), ptr(out), c_int(n)))
    print(f"  {n} values: {ms:.3f} ms, {3 * 4 * n / ms / 1e6:.0f} GB/s"
          f" (torch: {time_ms(lambda: torch.add(x, y, out=out)):.3f} ms)\n")  # fmt: skip

    print("softmax_rows.cu")
    lib = build(nvcc, "softmax_rows", arch)
    rows, cols = 4096, 4096
    x = torch.randn(rows, cols, device="cuda")
    out = torch.empty_like(x)
    want = torch.softmax(x, dim=-1)
    code = lib.launch_softmax_rows(ptr(x), ptr(out), c_int(rows), c_int(cols))
    check("softmax_rows", code, out, want, 1e-6)
    ms = time_ms(lambda: lib.launch_softmax_rows(ptr(x), ptr(out), c_int(rows), c_int(cols)))
    print(f"  {rows} x {cols}: {ms:.3f} ms, useful {2 * 4 * x.numel() / ms / 1e6:.0f} GB/s"
          f" (torch.softmax: {time_ms(lambda: torch.softmax(x, dim=-1)):.3f} ms)\n")  # fmt: skip

    print("matmul_tiled.cu")
    lib = build(nvcc, "matmul_tiled", arch)
    m = n_ = k = 2048
    a, b = torch.randn(m, k, device="cuda"), torch.randn(k, n_, device="cuda")
    c = torch.empty(m, n_, device="cuda")
    code = lib.launch_matmul_tiled(ptr(a), ptr(b), ptr(c), c_int(m), c_int(n_), c_int(k))
    torch.backends.cuda.matmul.allow_tf32 = False  # an exact float32 reference
    check("matmul_tiled", code, c, a @ b, 1e-2)
    ms = time_ms(lambda: lib.launch_matmul_tiled(ptr(a), ptr(b), ptr(c), m, n_, k), 10)
    flops = 2 * m * n_ * k
    print(f"  {m} x {n_} x {k}: {ms:.2f} ms, {flops / ms / 1e9:.2f} TFLOPS"
          f" (torch, cuBLAS: {flops / time_ms(lambda: a @ b, 10) / 1e9:.2f} TFLOPS)")  # fmt: skip


if __name__ == "__main__":
    main()
