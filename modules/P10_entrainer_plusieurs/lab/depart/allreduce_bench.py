"""How fast can the ranks exchange gradients? Time all_reduce for several sizes (P10 lab).

    torchrun --standalone --nproc-per-node 2 allreduce_bench.py          # one machine
    torchrun --nnodes 2 … allreduce_bench.py                             # two machines (step F)

For each size: the median time of one all_reduce (SUM) of a float32 tensor, then two
bandwidths, as NVIDIA's nccl-tests report them:
- algbw = size / time: the "data rate" seen by the program;
- busbw = algbw × 2 (N − 1) / N: what each link really carries in a ring all-reduce
  (P10 §2), to compare with the hardware (a network card, PCIe, NVLink).
"""

import argparse
import statistics
import time

import torch
import torch.distributed as dist


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-mib", type=int, default=64, help="largest tensor, in MiB")
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend)
    rank, world = dist.get_rank(), dist.get_world_size()
    device = (
        torch.device("cuda", rank % torch.cuda.device_count())
        if backend == "nccl"
        else torch.device("cpu")
    )
    if backend == "nccl":
        torch.cuda.set_device(device)
    if rank == 0:
        print(f"{world} ranks, backend {backend}, device {device.type}")
        print(f"{'size':>10s} {'time':>10s} {'algbw':>11s} {'busbw':>11s}")
    size = 1024  # bytes: 1 KiB, then x4 up to --max-mib
    while size <= args.max_mib * 2**20:
        tensor = torch.ones(size // 4, device=device)
        times = []
        for k in range(args.repeats + 2):
            dist.barrier()
            if backend == "nccl":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            dist.all_reduce(tensor)
            if backend == "nccl":
                torch.cuda.synchronize(device)
            if k >= 2:  # two warm-up calls
                times.append(time.perf_counter() - started)
        seconds = statistics.median(times)
        algbw = size / seconds / 1e9
        busbw = algbw * 2 * (world - 1) / world
        if rank == 0:
            label = f"{size // 2**20} MiB" if size >= 2**20 else f"{size // 2**10} KiB"
            print(
                f"{label:>10s} {seconds * 1e3:8.2f} ms {algbw:7.2f} GB/s {busbw:7.2f} GB/s",
                flush=True,
            )
        size *= 4
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
