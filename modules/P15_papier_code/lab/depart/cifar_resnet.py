"""P15 lab · The CIFAR-10 ResNets of the paper, section 4.2 (provided, read it with the paper).

He et al., "Deep Residual Learning for Image Recognition", arXiv 1512.03385, §4.2, translated
sentence by sentence (P15 §2 and §6):

- "The network inputs are 32×32 images" → no 7×7 stem, no max pooling (that is ImageNet's);
- "The first layer is 3×3 convolutions" → ``conv1``: 3 → 16 channels;
- "a stack of 6n layers with 3×3 convolutions on the feature maps of sizes {32, 16, 8}
  respectively, with 2n layers for each feature map size. The numbers of filters are
  {16, 32, 64} respectively" → three stages of n basic blocks (2 convolutions each);
- "The subsampling is performed by convolutions with a stride of 2" → the first block of
  stages 2 and 3 has stride 2;
- "The network ends with a global average pooling, a 10-way fully-connected layer, and
  softmax" → ``avgpool`` + ``fc`` (the softmax is in the loss);
- "we use identity shortcuts in all cases (i.e., option A)" → when the size changes, the
  shortcut takes one pixel out of two and pads the new channels with zeros: no parameter;
- "6n+2 stacked weighted layers": n = 3 gives ResNet-20, n = 18 ResNet-110;
- §3.4: batch normalization right after each convolution and before the activation; the
  weights initialized as in He et al. 2015 (Kaiming normal).

    python cifar_resnet.py            # parameter counts of ResNet-20, 32, 44, 56 and 110
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ShortcutA(nn.Module):
    """Option A: identity, or subsample by 2 and zero-pad the extra channels (no parameter)."""

    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.stride = stride
        self.extra = out_channels - in_channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stride == 1 and self.extra == 0:
            return x
        x = x[:, :, :: self.stride, :: self.stride]
        # F.pad pads the last dimensions first: (W left, W right, H top, H bottom, C front, C back)
        half = self.extra // 2
        return F.pad(x, (0, 0, 0, 0, half, self.extra - half))


class CifarBlock(nn.Module):
    """Two 3×3 convolutions, each followed by batch norm; ReLU after the addition."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = ShortcutA(in_channels, out_channels, stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class CifarResNet(nn.Module):
    """ResNet-(6n+2) for 32×32 images: 16, 32 and 64 channels, n blocks per stage."""

    def __init__(self, n: int, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        blocks, channels = [], 16
        for stage, width in enumerate((16, 32, 64)):
            for i in range(n):
                stride = 2 if stage > 0 and i == 0 else 1
                blocks.append(CifarBlock(channels, width, stride))
                channels = width
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(64, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.blocks(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


def resnet20(num_classes: int = 10) -> CifarResNet:
    return CifarResNet(3, num_classes)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    for n in (3, 5, 7, 9, 18):
        model = CifarResNet(n)
        out = model(torch.zeros(2, 3, 32, 32))
        print(
            f"ResNet-{6 * n + 2}: {count_parameters(model):,} parameters, output {tuple(out.shape)}"
        )
