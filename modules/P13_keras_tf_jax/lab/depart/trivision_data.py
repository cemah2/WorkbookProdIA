"""TriVision's images for the lab's scripts, without any deep learning framework (P13 lab).

Only NumPy: the scripts that do not need Keras (the LiteRT benchmark, pure JAX, the parent
process of check_portable.py) import this module and nothing heavier.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "trivision_64x48.npz"
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

# Your katas (mon_travail/P13_keras_tf_jax/katas/), imported by the lab's scripts.
sys.path.insert(0, str(HERE.parent / "katas"))


def load_split(part: str, path: Path = DATA) -> tuple[np.ndarray, np.ndarray]:
    """Images uint8 (N, 3, 48, 64), PyTorch layout, and labels int64 (N,) of one split."""
    with np.load(path) as archive:
        return archive[f"x_{part}"], archive[f"y_{part}"]


def to_keras_images(images: np.ndarray) -> np.ndarray:
    """uint8 (N, 3, H, W) -> float32 (N, H, W, 3) in [0, 1]: what the Keras model expects."""
    return np.ascontiguousarray(images.transpose(0, 2, 3, 1)).astype(np.float32) / 255
