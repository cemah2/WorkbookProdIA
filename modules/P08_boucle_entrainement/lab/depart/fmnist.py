"""Fashion-MNIST for the P08 lab: data, loaders, model and the two loops (provided, read it).

Every script of the lab imports this file. Nothing here is new compared to chapter 23 of
workbookIA; what is new is how train.py assembles it (P08 §2 and §3).
"""

import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

CLASSES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]  # fmt: skip
MEAN, STD = 0.2860, 0.3530  # of the 60 000 training images (pixels divided by 255)
VAL_SIZE = 10_000  # taken from the training images; the test set is used once, at the end


def set_seeds(seed: int) -> None:
    """Seed Python's and PyTorch's global generators (P08 §3)."""
    random.seed(seed)
    torch.manual_seed(seed)


def load_fashion_mnist(root: str | Path, train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Images (N, 28, 28) uint8 and labels (N,) int64; downloads once into ``root``.

    torchvision checks the MD5 checksum of each downloaded file.
    """
    data = datasets.FashionMNIST(str(root), train=train, download=True)
    return data.data, data.targets


class FashionMNISTDataset(Dataset):
    """Map-style dataset: ``dataset[i]`` is ``(image (1, 28, 28) float32 normalized, label)``."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor) -> None:
        self.images = images  # uint8, kept small in memory; converted one example at a time
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = (self.images[index].float() / 255 - MEAN) / STD
        return x.unsqueeze(0), self.labels[index]


def build_loaders(
    root: str | Path,
    batch_size: int = 128,
    seed: int = 0,
    num_workers: int = 0,
    train_size: int | None = None,
) -> tuple[DataLoader, DataLoader, DataLoader, torch.Generator]:
    """Train, validation and test loaders, and the generator that shuffles the training one.

    The validation set is a fixed random part of the training images (``VAL_SIZE``), drawn
    with its own generator: it does not change with ``seed``. ``train_size`` keeps only the
    first images of the rest (fast mode).
    """
    images, labels = load_fashion_mnist(root, train=True)
    order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(2026))
    val_idx, train_idx = order[:VAL_SIZE], order[VAL_SIZE:]
    if train_size is not None:
        train_idx = train_idx[:train_size]
    test_images, test_labels = load_fashion_mnist(root, train=False)

    generator = torch.Generator().manual_seed(seed)  # decides the order of the mini-batches
    common = {"batch_size": batch_size, "num_workers": num_workers}
    train = DataLoader(
        FashionMNISTDataset(images[train_idx], labels[train_idx]),
        shuffle=True,
        generator=generator,
        **common,
    )
    val = DataLoader(FashionMNISTDataset(images[val_idx], labels[val_idx]), **common)
    test = DataLoader(FashionMNISTDataset(test_images, test_labels), **common)
    return train, val, test, generator


def build_model(dropout: float = 0.3) -> nn.Sequential:
    """A small CNN (106 000 parameters): two convolution blocks, then two dense layers."""
    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),  # (N, 16, 28, 28)
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.MaxPool2d(2),  # (N, 16, 14, 14)
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),  # (N, 32, 7, 7)
        nn.Flatten(),  # (N, 1568)
        nn.Dropout(dropout),
        nn.Linear(32 * 7 * 7, 64),
        nn.ReLU(),
        nn.Linear(64, len(CLASSES)),  # logits
    )


def train_one_epoch(model, loader, optimizer, max_grad_norm: float | None = None) -> dict:
    """One epoch; returns the mean loss over examples and the mean gradient norm (P08 §2)."""
    model.train()
    total, count, norms = 0.0, 0, []
    for inputs, labels in loader:
        loss = F.cross_entropy(model(inputs), labels)
        optimizer.zero_grad()
        loss.backward()
        # total norm of all the gradients; clips them only if max_grad_norm is given
        norm = nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm or float("inf"))
        optimizer.step()
        total += loss.item() * len(labels)
        count += len(labels)
        norms.append(norm.item())
    return {"train_loss": total / count, "grad_norm": sum(norms) / len(norms)}


@torch.inference_mode()
def evaluate(model, loader) -> dict:
    """Mean loss and accuracy over all the examples, in eval mode; restores the mode."""
    was_training = model.training
    model.eval()
    total, correct, count = 0.0, 0, 0
    for inputs, labels in loader:
        logits = model(inputs)
        total += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        count += len(labels)
    model.train(was_training)
    return {"loss": total / count, "accuracy": correct / count}
