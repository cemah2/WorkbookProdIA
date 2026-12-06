"""The data of PJ3, prepared once from the TriVision cache of PJ2 (J1).

    uv run python -m trivision_serve.data --cache /data/trivision/cache_128x96.pt --out data

Writes in ``data/`` (never versioned):
- ``val.npz``: the 378 VALIDATION images (uint8, (N, 3, 96, 128)) and their labels: the
  release gate measures accuracy and agreement on them, and the traffic tools send them as
  the "camera" of the line. The TEST images stay untouched: PJ2 evaluated them once;
- ``calib.npz``: 256 TRAINING images drawn at random (seed 0): the calibration of the int8
  quantization (never validation images, which judge the quantized model);
- ``reference.npz``: the brightness and contrast of the 1 765 training images: the reference
  of the drift monitor, shipped with every model;
- ``source.json``: the SHA-256 of the cache and the counts, for the lineage of the models.

Only this command reads the PyTorch cache; everything else needs NumPy alone.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from trivision_serve import CLASSES
from trivision_serve.features import image_features

CALIBRATION_IMAGES = 256


def load_images(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """``(images, labels)`` of an ``.npz`` written by this module (val.npz, calib.npz)."""
    with np.load(path) as data:
        return data["images"], data["labels"]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(cache: Path, out: Path) -> dict:
    """Write val.npz, calib.npz, reference.npz and source.json; return source.json's content."""
    import torch  # only here: the rest of the project runs without PyTorch

    tensors = torch.load(cache, weights_only=True)
    out.mkdir(parents=True, exist_ok=True)
    train = tensors["train"]["images"].numpy()
    train_labels = tensors["train"]["labels"].numpy()
    val = tensors["val"]["images"].numpy()
    val_labels = tensors["val"]["labels"].numpy()
    np.savez(out / "val.npz", images=val, labels=val_labels)
    picks = np.random.default_rng(0).permutation(len(train))[:CALIBRATION_IMAGES]
    np.savez(out / "calib.npz", images=train[picks], labels=train_labels[picks])
    np.savez(out / "reference.npz", **image_features(train))
    source = {
        "cache": str(cache),
        "cache_sha256": file_sha256(cache),
        "train": len(train),
        "val": len(val),
        "calibration": CALIBRATION_IMAGES,
        "val_per_class": dict(
            zip(CLASSES, np.bincount(val_labels, minlength=6).tolist(), strict=True)
        ),
    }
    (out / "source.json").write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    return source


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare data/ from the PJ2 cache")
    parser.add_argument("--cache", type=Path, default=Path("/data/trivision/cache_128x96.pt"))
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    source = prepare(args.cache, args.out)
    print(f"cache {args.cache}: SHA-256 {source['cache_sha256'][:16]}…")
    print(f"{args.out}/val.npz: {source['val']} images, per class {source['val_per_class']}")
    print(f"{args.out}/calib.npz: {source['calibration']} training images (seed 0)")
    print(f"{args.out}/reference.npz: brightness and contrast of {source['train']} images")


if __name__ == "__main__":
    main()
