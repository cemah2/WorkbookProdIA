"""P18 lab · The networks we train on the CPU (provided).

    python models.py        # parameter counts and output shapes

- ``encoder(width)``: TriNet (P09, PJ2, P16) without its head. An image (3, 48, 64) becomes
  a vector of ``8 * width`` numbers (the *representation*, the one we evaluate).
- ``projector(dim_in)``: SimCLR's projection head, a 2-layer MLP used during pre-training
  only; the loss sees its output, the evaluation never does (P18 §2).
- ``classifier(width)``: the encoder followed by a linear head over the 6 classes, for the
  supervised baseline and for fine-tuning.
"""

from __future__ import annotations

import torch
from torch import nn


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


def encoder(width: int = 32) -> nn.Sequential:
    """TriNet without its head: (B, 3, 48, 64) → (B, 8 * width)."""
    w = width
    return nn.Sequential(
        nn.Conv2d(3, w, 3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(w),
        nn.ReLU(),
        conv_block(w, 2 * w),
        conv_block(2 * w, 4 * w),
        conv_block(4 * w, 8 * w),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )


def projector(dim_in: int, hidden: int = 256, dim_out: int = 128) -> nn.Sequential:
    """SimCLR's projection head g: Linear, batch norm, ReLU, Linear."""
    return nn.Sequential(
        nn.Linear(dim_in, hidden, bias=False),
        nn.BatchNorm1d(hidden),
        nn.ReLU(),
        nn.Linear(hidden, dim_out),
    )


def classifier(width: int = 32, num_classes: int = 6) -> nn.Sequential:
    """Encoder + linear head; ``model[0]`` is the encoder, ``model[1]`` the head."""
    return nn.Sequential(encoder(width), nn.Linear(8 * width, num_classes))


def count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


if __name__ == "__main__":
    enc, proj = encoder(), projector(256)
    x = torch.zeros(2, 3, 48, 64)
    print(f"encoder: {count(enc):,} parameters, output {tuple(enc(x).shape)}")
    print(f"projector: {count(proj):,} parameters, output {tuple(proj(enc(x)).shape)}")
    print(f"classifier: {count(classifier()):,} parameters")
