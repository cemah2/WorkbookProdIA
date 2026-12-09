"""P16 lab · TriNet, the small CNN of P09 and PJ2, with a choice of normalization (provided).

    python models.py        # parameter counts of the three variants

``norm`` chooses the layer after each convolution (P16 §4):
- ``"bn"``: ``BatchNorm2d``, statistics of each channel over the batch (the default of P09);
- ``"ln"``: ``GroupNorm(1, C)``, statistics of each image over all its channels and pixels:
  the layer norm of a convolutional network (it does not depend on the other images);
- ``"none"``: no normalization; the convolutions then get their bias back.
"""

from __future__ import annotations

import torch
from torch import nn

NORMS = ("bn", "ln", "none")


def norm_layer(kind: str, channels: int) -> nn.Module:
    if kind == "bn":
        return nn.BatchNorm2d(channels)
    if kind == "ln":
        return nn.GroupNorm(1, channels)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"norm must be one of {NORMS}, got {kind!r}")


def conv_block(c_in: int, c_out: int, norm: str) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=norm == "none"),
        norm_layer(norm, c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


def trinet(norm: str = "bn", num_classes: int = 6, width: int = 24) -> nn.Sequential:
    """TriNet: a 3×3 convolution of stride 2, three blocks, global average pooling, a head."""
    w = width
    return nn.Sequential(
        nn.Conv2d(3, w, 3, stride=2, padding=1, bias=norm == "none"),
        norm_layer(norm, w),
        nn.ReLU(),
        conv_block(w, 2 * w, norm),
        conv_block(2 * w, 4 * w, norm),
        conv_block(4 * w, 8 * w, norm),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8 * w, num_classes),
    )


if __name__ == "__main__":
    for kind in NORMS:
        model = trinet(kind)
        n = sum(p.numel() for p in model.parameters())
        out = model(torch.zeros(2, 3, 48, 64))
        print(f"trinet(norm={kind!r}): {n:,} parameters, output {tuple(out.shape)}")
