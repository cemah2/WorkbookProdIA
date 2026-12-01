"""P08 · Images scrambled on their way to the model (P08.15, debugging).

TriVision's cameras give images as NumPy arrays of shape (N, H, W, C) (height, width,
channels: the "channels last" order of Pillow, OpenCV and Matplotlib), in uint8 from 0 to
255. ``to_model_input`` turns them into what a PyTorch convolution expects. A CNN fed with
its output learns almost nothing, without any error message. Find and fix the bug in YOUR
copy (mon_travail/P08_boucle_entrainement/katas/camera_bug.py), then run:

    python -m pytest modules/P08_boucle_entrainement/tests/test_camera_bug.py -q

Start by displaying one channel of one converted image next to the original.
"""

from collections.abc import Sequence

import numpy as np
import torch


def to_model_input(images: np.ndarray, mean: Sequence[float], std: Sequence[float]) -> torch.Tensor:
    """Turn uint8 images ``(N, H, W, C)`` into a normalized float32 tensor ``(N, C, H, W)``.

    Pixel ``images[n, h, w, c]`` becomes ``out[n, c, h, w] = (images[n, h, w, c] / 255 -
    mean[c]) / std[c]``. ``mean`` and ``std`` have one value per channel. The result is
    contiguous in memory.
    """
    x = torch.from_numpy(images).float() / 255
    x = (x - torch.tensor(mean)) / torch.tensor(std)  # broadcast over the last dimension, C
    # permute MOVES the channel axis (a view, P07 §1); reshape would only re-cut the memory
    return x.permute(0, 3, 1, 2).contiguous()
