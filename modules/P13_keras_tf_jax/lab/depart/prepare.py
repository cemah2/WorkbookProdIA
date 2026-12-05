"""Prepare TriVision's images for Keras, TensorFlow and JAX (P13 lab, step A).

The cache of P08 is a PyTorch file (``torch.save``). The scripts of this lab run with
other backends, and some of them never import PyTorch: this script copies the training
and validation images into a NumPy archive, readable by every framework. The test images
stay where they are, untouched (PJ2: the test set is used once, at the very end).

    python prepare.py --cache /data/trivision/cache_64x48.pt
"""

import argparse
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]


def main() -> None:
    parser = argparse.ArgumentParser(description="P13 lab, step A")
    parser.add_argument("--cache", type=Path, default=Path("/data/trivision/cache_64x48.pt"))
    parser.add_argument("--out", type=Path, default=HERE / "data" / "trivision_64x48.npz")
    args = parser.parse_args()

    cache = torch.load(args.cache, weights_only=True)  # plain tensors only: no pickle code
    arrays = {}
    for part in ("train", "val"):
        arrays[f"x_{part}"] = cache[part]["images"].numpy()  # uint8 (N, 3, 48, 64)
        arrays[f"y_{part}"] = cache[part]["labels"].numpy()  # int64 (N,)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **arrays)

    for part in ("train", "val"):
        x, y = arrays[f"x_{part}"], arrays[f"y_{part}"]
        counts = np.bincount(y, minlength=len(CLASSES)).tolist()
        print(f"{part}: images {x.dtype} {x.shape}, labels per class {counts}")
    print(f"{args.out.relative_to(HERE)}: {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
