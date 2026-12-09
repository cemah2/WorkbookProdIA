"""P17 lab · 🚀 The backends of SDPA on a GPU: math, memory-efficient, FlashAttention (provided).

    python sdpa_gpu_bench.py                   # on a Kaggle T4, or a Colab L4 (🚀⁺)
    python sdpa_gpu_bench.py --lengths 1024 4096 16384

For each length T, a causal attention of 16 heads of size 64, batch 4, in float16, forward and
backward, with each backend of ``F.scaled_dot_product_attention`` forced in turn
(``torch.nn.attention.sdpa_kernel``): MATH (the plain PyTorch formula, which stores the T x T
scores), EFFICIENT_ATTENTION (the memory-efficient kernel of xFormers, any GPU from sm50),
FLASH_ATTENTION (FlashAttention 2, from sm80: an Ampere, Ada or Hopper GPU, so an L4 but NOT a
T4, which is sm75) and CUDNN_ATTENTION (cuDNN, from sm80). It prints the GPU, the time of a
forward + backward (median of 10, CUDA events) and the peak memory, or why a backend refused.
"""

from __future__ import annotations

import argparse
import statistics
import warnings

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

BACKENDS = {
    "math": SDPBackend.MATH,
    "efficient": SDPBackend.EFFICIENT_ATTENTION,
    "flash": SDPBackend.FLASH_ATTENTION,
    "cudnn": SDPBackend.CUDNN_ATTENTION,
}


def bench(backend, length: int, batch: int, heads: int, head_dim: int) -> str:
    shape = (batch, heads, length, head_dim)
    q, k, v = (
        torch.randn(shape, device="cuda", dtype=torch.float16, requires_grad=True) for _ in range(3)
    )
    grad = torch.randn(shape, device="cuda", dtype=torch.float16)
    times = []
    try:
        with sdpa_kernel(backend), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for i in range(12):
                torch.cuda.synchronize()
                if i == 2:
                    torch.cuda.reset_peak_memory_stats()
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                out.backward(grad)
                end.record()
                torch.cuda.synchronize()
                if i >= 2:
                    times.append(start.elapsed_time(end))
                q.grad = k.grad = v.grad = None
    except RuntimeError as error:
        reason = " ".join(str(w.message) for w in caught)[:110] if caught else str(error)[:110]
        return f"refused: {reason}"
    except torch.OutOfMemoryError:
        return "out of memory"
    peak = torch.cuda.max_memory_allocated() / 2**20
    return f"{statistics.median(times):8.2f} ms {peak:8.0f} MiB"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lengths", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=64)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU: run this script on Kaggle (GPU T4 x2) or on a Colab L4")
    major, minor = torch.cuda.get_device_capability()
    print(f"GPU: {torch.cuda.get_device_name()} (sm{major}{minor}), torch {torch.__version__}")
    print(
        f"causal attention, batch {args.batch}, {args.heads} heads of {args.head_dim}, float16, "
        "forward + backward"
    )
    for length in args.lengths:
        for name, backend in BACKENDS.items():
            print(
                f"T = {length:6d}  {name:9s} "
                f"{bench(backend, length, args.batch, args.heads, args.head_dim)}"
            )
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
