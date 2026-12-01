"""P08 · Images and labels shuffled apart (P08.12, debugging).

``train_val_split`` cuts a data set of images into a training part and a validation part.
A model trained on its output stays at chance level (10 % for 10 classes), and its loss
does not move from ln 10 ≈ 2.30. Find and fix the bug in YOUR copy
(mon_travail/P08_boucle_entrainement/katas/split_bug.py), then run:

    python -m pytest modules/P08_boucle_entrainement/tests/test_split_bug.py -q

Start by looking at a few (image, label) pairs of the output: do they still match?
"""

import torch
from torch.utils.data import TensorDataset


def train_val_split(
    images: torch.Tensor, labels: torch.Tensor, val_fraction: float = 0.2, seed: int = 0
) -> tuple[TensorDataset, TensorDataset]:
    """Shuffle the examples, then cut them into (train, validation).

    ``images`` has shape ``(N, ...)``, ``labels`` shape ``(N,)``. The examples are put in a
    random order drawn from ``torch.Generator().manual_seed(seed)``; the first
    ``int(N * val_fraction)`` go to validation, the others to training. Every example keeps
    its own label.
    """
    generator = torch.Generator().manual_seed(seed)
    n_val = int(len(labels) * val_fraction)
    images = images[torch.randperm(len(images), generator=generator)]
    labels = labels[torch.randperm(len(labels), generator=generator)]
    val = TensorDataset(images[:n_val], labels[:n_val])
    train = TensorDataset(images[n_val:], labels[n_val:])
    return train, val
