"""The input features watched by the drift monitor (P12 §3), shared by the API and prepare.py."""

import numpy as np

FEATURES = ("brightness", "contrast")


def image_features(images: np.ndarray) -> dict[str, np.ndarray]:
    """For a batch of uint8 images (N, 3, H, W): the mean brightness of each image and its
    contrast (standard deviation of its pixels), both between 0 and 1."""
    pixels = images.reshape(len(images), -1).astype(np.float32) / 255
    return {"brightness": pixels.mean(axis=1), "contrast": pixels.std(axis=1)}
