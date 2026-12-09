"""P15 · ResNet-18 and ResNet-34 from the paper, interchangeable with torchvision (P15.4, P15.5).

He et al., "Deep Residual Learning for Image Recognition"
(arXiv 1512.03385): Table 1 for the architecture, §3.3 for the shortcuts, §3.4 for batch norm
and the initialization. The names of the modules follow torchvision, so that
``model.load_state_dict(torchvision_model.state_dict())`` works with ``strict=True``.

Run the tests (a few seconds):
    python -m pytest modules/P15_papier_code/tests/test_resnet.py -q
"""

from collections.abc import Sequence

import torch
from torch import nn


class BasicBlock(nn.Module):
    """The basic residual block of ResNet-18 and ResNet-34 (paper, Figure 2 and Table 1).

    ``out = relu(bn2(conv2(relu(bn1(conv1(x))))) + shortcut(x))`` where:

    - ``conv1``: 3×3 convolution, ``in_channels → out_channels``, stride ``stride``,
      padding 1, no bias (the batch norm that follows has its own shift);
    - ``conv2``: 3×3 convolution, ``out_channels → out_channels``, stride 1, padding 1, no bias;
    - ``bn1``, ``bn2``: ``nn.BatchNorm2d(out_channels)``, right after each convolution and
      before the activation (§3.4);
    - ``shortcut``: the identity when ``stride == 1`` and ``in_channels == out_channels``;
      otherwise a projection, option B of §3.3: an attribute ``downsample`` equal to
      ``nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
      nn.BatchNorm2d(out_channels))``. When there is no projection, ``downsample`` is ``None``.

    The attribute names (``conv1``, ``bn1``, ``conv2``, ``bn2``, ``downsample``) are those of
    torchvision's ``BasicBlock``: the keys of ``state_dict()`` must be identical.

    Raises:
        ValueError: if a number of channels is < 1 or ``stride`` is not 1 or 2.

    Example:
        >>> block = BasicBlock(64, 128, stride=2)
        >>> block(torch.zeros(1, 64, 56, 56)).shape
        torch.Size([1, 128, 28, 28])
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        raise NotImplementedError("P15.4")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("P15.4")


class ResNet(nn.Module):
    """ResNet for ImageNet-sized images with basic blocks (paper, Table 1, 18 and 34 layers).

    ``layers`` gives the number of blocks of the four stages: ``[2, 2, 2, 2]`` for ResNet-18,
    ``[3, 4, 6, 3]`` for ResNet-34. The attributes, in the order of the forward pass:

    - ``conv1``: 7×7 convolution, 3 → 64 channels, stride 2, padding 3, no bias;
      ``bn1``: ``BatchNorm2d(64)``; ReLU;
    - ``maxpool``: ``nn.MaxPool2d(3, stride=2, padding=1)``;
    - ``layer1`` … ``layer4``: ``nn.Sequential`` of ``BasicBlock`` with 64, 128, 256 and 512
      channels; the first block of ``layer2``, ``layer3`` and ``layer4`` has stride 2 (it
      halves the height and width), all the others stride 1;
    - ``avgpool``: ``nn.AdaptiveAvgPool2d((1, 1))``, then flatten;
    - ``fc``: ``nn.Linear(512, num_classes)``.

    Initialization (the paper says "as in [13]", He et al. 2015; torchvision chose):
    every ``nn.Conv2d`` weight with ``nn.init.kaiming_normal_(w, mode="fan_out",
    nonlinearity="relu")``; every ``BatchNorm2d`` with weight 1 and bias 0; ``fc`` keeps
    PyTorch's default. With ``zero_init_residual=True``, the weight of the LAST batch norm of
    every block (``bn2``) is set to 0, so that each block starts as the identity (the "zero γ"
    trick of Goyal et al. 2017, in Bag of Tricks §3.1).

    Input: (N, 3, H, W) float, any H and W ≥ 32 (224 for ImageNet). Output: (N, num_classes).

    Raises:
        ValueError: if ``layers`` does not have 4 elements, all >= 1, or ``num_classes`` < 1.
    """

    def __init__(
        self, layers: Sequence[int], num_classes: int = 1000, zero_init_residual: bool = False
    ) -> None:
        super().__init__()
        raise NotImplementedError("P15.5")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("P15.5")


def resnet18(num_classes: int = 1000) -> ResNet:
    """ResNet-18: ``ResNet([2, 2, 2, 2], num_classes)``."""
    raise NotImplementedError("P15.5")


def resnet34(num_classes: int = 1000) -> ResNet:
    """ResNet-34: ``ResNet([3, 4, 6, 3], num_classes)``."""
    raise NotImplementedError("P15.5")


def count_parameters(model: nn.Module) -> int:
    """Provided: the number of trainable numbers (parameters, not buffers) of ``model``."""
    return sum(p.numel() for p in model.parameters())
