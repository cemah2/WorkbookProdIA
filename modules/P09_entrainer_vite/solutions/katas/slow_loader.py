"""P09 · The DataLoader that makes a fast machine wait (P09.11, debugging).

``ArrayImages`` serves TriVision images stored in a NumPy file (``.npz``: several arrays in
one zip archive). Training with it is very slow, and the profiler shows almost all the
time inside the data loading, not in the model. Find and fix the bug in YOUR copy
(mon_travail/P09_entrainer_vite/katas/slow_loader.py), then run:

    python -m pytest modules/P09_entrainer_vite/tests/test_slow_loader.py -q

Time one ``dataset[i]`` for a file of 100 images, then of 1 000: what do you notice?
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class ArrayImages(Dataset):
    """Images and labels saved with ``np.savez(path, images=…, labels=…)``.

    ``images`` is a uint8 array of shape ``(N, 3, H, W)``, ``labels`` an int64 array of
    shape ``(N,)``. ``dataset[i]`` returns ``(image, label)``: the image as a float32 tensor
    ``(3, H, W)`` normalized as ``(pixel / 255 - mean[c]) / std[c]``, the label as a 0-d
    int64 tensor. The file, and each array in it, must be read only once, whatever the
    number of items served.
    """

    def __init__(
        self, path: str | Path, mean: tuple[float, float, float], std: tuple[float, float, float]
    ) -> None:
        self.path = Path(path)
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        # Read ONCE: in an .npz, data["images"] reads and copies the WHOLE array from the
        # archive every time it is accessed; the bug did it at every __getitem__, so N
        # times per epoch.
        with np.load(self.path) as data:
            self.images = torch.from_numpy(data["images"])
            self.labels = torch.from_numpy(data["labels"])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = self.images[index]
        return (image.float() / 255 - self.mean) / self.std, self.labels[index]
