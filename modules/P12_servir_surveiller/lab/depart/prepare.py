"""Prepare the data of the P12 lab from the TriVision cache of P09 (step A).

    python prepare.py --cache /data/trivision/cache_128x96.pt

Writes:
- ``data/val.npz``: the 378 validation images (uint8, (N, 3, 96, 128)) and their labels:
  the "production traffic" that the clients send to the services (the test images stay
  untouched, as in PJ2);
- ``api/model/reference.npz``: the features of the 1 765 TRAINING images (brightness and
  contrast, ``api/features.py``): the reference of the drift monitor, what the model saw
  during its training. It goes into the image of the API, with the model.

Only this script needs PyTorch (to read the cache); the services and the clients need
NumPy alone.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "api"))
from features import image_features  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Write data/val.npz and api/model/reference.npz")
    parser.add_argument("--cache", type=Path, default=Path("/data/trivision/cache_128x96.pt"))
    args = parser.parse_args()
    tensors = torch.load(args.cache)
    (HERE / "data").mkdir(exist_ok=True)
    (HERE / "api" / "model").mkdir(exist_ok=True)
    images = tensors["val"]["images"].numpy()
    labels = tensors["val"]["labels"].numpy()
    np.savez(HERE / "data" / "val.npz", images=images, labels=labels)
    print(f"data/val.npz: images {images.dtype} {tuple(images.shape)}, "
          f"labels per class {np.bincount(labels).tolist()}")  # fmt: skip
    reference = image_features(tensors["train"]["images"].numpy())
    np.savez(HERE / "api" / "model" / "reference.npz", **reference)
    summary = ", ".join(f"{k} {v.mean():.3f} ± {v.std():.3f}" for k, v in reference.items())
    print(f"api/model/reference.npz: {len(reference['brightness'])} training images; {summary}")


if __name__ == "__main__":
    main()
