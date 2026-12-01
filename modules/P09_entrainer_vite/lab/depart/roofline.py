"""Compute-bound or memory-bound? Measure this machine's two ceilings (P09 lab, step F).

Uses YOUR katas: benchmark (P09.7) to time, linear_flops and conv2d_flops (P09.8) to count.

    python roofline.py              # table + roofline_2t.png (2t: the number of threads)
    python roofline.py --threads 1  # the same with one thread: roofline_1t.png

1. The compute ceiling: the best GFLOP/s of large matrix products (float32).
2. The memory ceiling: the best GB/s of four operations that compute almost nothing (a copy,
   an addition, a relu, a sum) on arrays bigger than the caches.
3. A few operations, each with its arithmetic intensity (FLOPs per byte moved, counting the
   bytes that must at least be read and written once), its measured speed, and the speed
   the roofline allows: min(compute ceiling, intensity x memory ceiling).
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "katas"))  # your katas
from flops import conv2d_flops, linear_flops  # noqa: E402
from timer import benchmark  # noqa: E402

FLOAT = 4  # bytes per float32


def compute_ceiling() -> float:
    best = 0.0
    for n in (512, 1024, 2048):
        a, b = torch.randn(n, n), torch.randn(n, n)
        seconds = benchmark(lambda a=a, b=b: a @ b, warmup=2, repeats=5)["median"]
        gflops = linear_flops(n, n, n) / seconds / 1e9
        print(f"   matmul {n}x{n}: {gflops:7.1f} GFLOP/s")
        best = max(best, gflops)
    return best


def memory_ceiling(megabytes: int = 512) -> float:
    """Best GB/s of four operations that compute almost nothing, on arrays bigger than caches."""
    n = megabytes * 2**20 // FLOAT
    x, y, z = torch.rand(n), torch.rand(n), torch.empty(n)
    kernels = {  # name: (function, number of arrays read or written)
        "z.copy_(x)": (lambda: z.copy_(x), 2),
        "torch.add(x, y, out=z)": (lambda: torch.add(x, y, out=z), 3),  # out=: no new tensor
        "torch.relu_(x), in place": (lambda: torch.relu_(x), 2),
        "x.sum()": (x.sum, 1),
    }
    best = 0.0
    for name, (fn, arrays) in kernels.items():
        seconds = benchmark(fn, warmup=2, repeats=5)["median"]
        gbps = arrays * n * FLOAT / seconds / 1e9
        print(f"   {name:26s} {gbps:6.1f} GB/s")
        best = max(best, gbps)
    return best


def operations() -> list[tuple[str, object, int, int]]:
    """(name, function, FLOPs, minimal bytes moved) of each operation to place."""
    n = 2**27  # 128 M elements: 512 MB in float32
    x, y, z = torch.rand(n), torch.rand(n), torch.empty(n)
    ops = [  # one addition per element: 1 FLOP for 12 bytes read or written
        ("z = x + y (128 M)", lambda: torch.add(x, y, out=z), n, 3 * n * FLOAT),
    ]
    k = 16384
    w = torch.randn(k, k)  # 1 GiB of weights
    for batch in (1, 16, 256, 1024):
        a = torch.randn(batch, k)
        moved = (w.numel() + a.numel() + batch * k) * FLOAT  # weights, input, output
        ops.append((f"linear {k}->{k}, batch {batch}", lambda a=a: a @ w.T,
                    linear_flops(batch, k, k), moved))  # fmt: skip
    # the second conv layer of fast_train.py's model: 24 -> 48 channels, 64x48, batch 64
    image, kernel = torch.randn(64, 24, 48, 64), torch.randn(48, 24, 3, 3)
    moved = (image.numel() + kernel.numel() + 64 * 48 * 48 * 64) * FLOAT
    ops.append(("conv 3x3 24->48, 64x48, batch 64", lambda: F.conv2d(image, kernel, padding=1),
                conv2d_flops(64, 24, 48, 3, 48, 64), moved))  # fmt: skip
    return ops


def plot(peak: float, bandwidth: float, points: list[tuple[str, float, float]]) -> str:
    import matplotlib  # noqa: PLC0415 (only the figure needs it)

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    balance = peak / bandwidth
    intensities = [0.03, balance, 3000]  # the roof: a slope, a corner, a flat part
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(
        intensities,
        [min(peak, i * bandwidth) for i in intensities],
        color="black",
        label="roofline",
    )
    ax.axvline(balance, color="grey", linestyle=":", label=f"balance point {balance:.1f} FLOP/byte")
    for name, intensity, gflops in points:
        ax.plot(intensity, gflops, "o", label=name)
    ax.legend(fontsize=7, loc="lower right")
    ax.set(xscale="log", yscale="log", xlabel="arithmetic intensity (FLOP per byte)",
           ylabel="GFLOP/s", title="roofline of this machine (float32)")  # fmt: skip
    fig.tight_layout()
    name = f"roofline_{torch.get_num_threads()}t.png"
    fig.savefig(name, dpi=110)
    return name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--threads", type=int, default=0, help="torch.set_num_threads (0: default)")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    print(f"{torch.get_num_threads()} threads")
    peak = compute_ceiling()
    bandwidth = memory_ceiling()
    print(f"compute ceiling {peak:.0f} GFLOP/s; memory ceiling {bandwidth:.1f} GB/s; "
          f"balance point {peak / bandwidth:.1f} FLOP/byte")  # fmt: skip
    print(f"{'operation':34s} {'FLOP/byte':>9s} {'GFLOP/s':>9s} {'roofline':>9s} {'share':>6s}")
    points = []
    for name, fn, flops, moved in operations():
        seconds = benchmark(fn, warmup=2, repeats=5)["median"]
        intensity, gflops = flops / moved, flops / seconds / 1e9
        bound = min(peak, intensity * bandwidth)
        print(f"{name:34s} {intensity:9.2f} {gflops:9.1f} {bound:9.1f} {gflops / bound:6.0%}")
        points.append((name, intensity, gflops))
    print(f"figure: {plot(peak, bandwidth, points)}")


if __name__ == "__main__":
    main()
