"""How long does ONE epoch of data loading take, without any training? (P08 lab, step G).

Two ways to feed the 1 765 training images of TriVision: decode each JPEG (512 x 384) and
shrink it at every epoch, or read the small tensors of the cache. Each with 0, 2 or 4
worker processes.

    python bench_loading.py                      # data in /data/trivision
    python bench_loading.py /data/trivision 0 2 4 8
"""

import sys
import time
import warnings
from pathlib import Path

import torch
import trivision
from mystery_train import CachedImages
from torch.utils.data import DataLoader


def one_epoch(dataset, num_workers: int) -> float:
    loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=num_workers,
                        generator=torch.Generator().manual_seed(0))  # fmt: skip
    started = time.perf_counter()
    for _images, _labels in loader:
        pass
    return time.perf_counter() - started


def main() -> None:
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/data/trivision")
    workers = [int(w) for w in sys.argv[2:]] or [0, 2, 4]
    jpeg = trivision.TriVisionImages(dest, "train")
    cache = CachedImages(str(dest / "cache_64x48.pt"), "train")
    print(f"{len(jpeg)} images; {torch.get_num_threads()} threads available to PyTorch")
    for name, dataset in (("JPEG", jpeg), ("cache", cache)):
        for n in workers:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                seconds = one_epoch(dataset, n)
            flag = "  (warning: more workers than suggested)" if caught else ""
            print(f"{name:5s}  num_workers={n}: {seconds:6.2f} s per epoch{flag}")


if __name__ == "__main__":
    main()
