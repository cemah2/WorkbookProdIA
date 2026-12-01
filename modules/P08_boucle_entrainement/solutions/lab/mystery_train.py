"""The TriVision classifier of the inquiry, FIXED (P08 lab, step H; reference).

The three bugs and their fixes are marked "BUG A", "BUG B", "BUG C".

Original description: a first TriVision classifier whose loss did not go down.

A colleague wrote this script before leaving on holiday. "It runs, but it does not learn;
can you have a look?" There is no error message. Find out why, with the method of P08 §4,
one check at a time, and write down your inquiry (symptom, hypothesis, check, conclusion).

    python mystery_train.py                   # 15 epochs, about 30 s on the dev VM
    python mystery_train.py --epochs 3        # quicker, while investigating

The pieces are importable, to probe them one by one in Python:
    from mystery_train import Config, build_loaders, build_model, build_optimizer
"""

import argparse
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
MEAN = (0.6718, 0.6391, 0.6049)  # per channel, of the training images (trivision.py cache)
STD = (0.2004, 0.2006, 0.2237)


@dataclass
class Config:
    cache: str = "/data/trivision/cache_64x48.pt"
    epochs: int = 15
    batch_size: int = 32
    lr: float = 3e-3
    seed: int = 0


class CachedImages(Dataset):
    """One split of the cache written by ``trivision.py cache``: normalized images, labels."""

    def __init__(self, cache: str, part: str) -> None:
        data = torch.load(cache, weights_only=True)[part]
        self.images, self.labels = data["images"], data["labels"]
        self.mean = torch.tensor(MEAN).view(3, 1, 1)
        self.std = torch.tensor(STD).view(3, 1, 1)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = (self.images[index].float() / 255 - self.mean) / self.std
        return image, self.labels[index]


def build_loaders(config: Config) -> tuple[DataLoader, DataLoader]:
    generator = torch.Generator().manual_seed(config.seed)
    # BUG A: the split file is sorted by file name, hence by class: without shuffle, every
    # batch held one class, and the model learned "the class of the moment"
    train = DataLoader(
        CachedImages(config.cache, "train"),
        batch_size=config.batch_size,
        shuffle=True,
        generator=generator,
    )
    val = DataLoader(CachedImages(config.cache, "val"), batch_size=128)
    return train, val


def conv_block(n_in: int, n_out: int) -> list[nn.Module]:
    return [
        nn.Conv2d(n_in, n_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(n_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    ]


def dense(n_in: int, n_out: int) -> list[nn.Module]:
    return [nn.Linear(n_in, n_out), nn.ReLU()]


def build_model(n_classes: int = len(CLASSES)) -> nn.Sequential:
    return nn.Sequential(
        *conv_block(3, 16),  # (N, 16, 24, 32)
        *conv_block(16, 32),  # (N, 32, 12, 16)
        *conv_block(32, 64),  # (N, 64, 6, 8)
        nn.AdaptiveAvgPool2d(1),  # (N, 64, 1, 1)
        nn.Flatten(),  # (N, 64)
        nn.Linear(64, n_classes),  # BUG B: dense() added a ReLU after the logits (never < 0)
    )


def build_optimizer(model: nn.Module, config: Config):
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)  # -10 %/epoch
    return optimizer, scheduler


def train_one_epoch(model, loader, optimizer, scheduler) -> float:
    model.train()
    total, count = 0.0, 0
    for images, labels in loader:
        loss = F.cross_entropy(model(images), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(labels)
        count += len(labels)
    return total / count


@torch.inference_mode()
def evaluate(model, loader) -> tuple[float, float]:
    model.eval()
    total, correct, count = 0.0, 0, 0
    for images, labels in loader:
        logits = model(images)
        total += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        count += len(labels)
    model.train()
    return total / count, correct / count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=Config.cache)
    parser.add_argument("--epochs", type=int, default=Config.epochs)
    args = parser.parse_args()
    config = Config(cache=args.cache, epochs=args.epochs)
    torch.manual_seed(config.seed)
    train_loader, val_loader = build_loaders(config)
    model = build_model()
    optimizer, scheduler = build_optimizer(model, config)
    for epoch in range(1, config.epochs + 1):
        started = time.perf_counter()
        lr = scheduler.get_last_lr()[0]
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler)
        scheduler.step()  # BUG C: once per EPOCH (it was called after every batch: 0.9 ** 56)
        val_loss, val_acc = evaluate(model, val_loader)
        seconds = time.perf_counter() - started
        print(f"epoch {epoch:2d}  train_loss {train_loss:.4f}  val_loss {val_loss:.4f}  "
              f"val_acc {val_acc:.3f}  lr {lr:.1e}  {seconds:.1f} s")  # fmt: skip


if __name__ == "__main__":
    main()
