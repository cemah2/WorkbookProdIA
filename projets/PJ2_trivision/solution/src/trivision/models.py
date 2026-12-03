"""The models: P09's small CNN, ResNet-18 from scratch, ResNet-18 pretrained on ImageNet."""

import shutil
import urllib.request
from pathlib import Path

import torch
from torch import nn
from torchvision.models import resnet18

from trivision.data import IMAGENET_MEAN, IMAGENET_STD, TRIVISION_MEAN, TRIVISION_STD, sha256_of

# torchvision's ImageNet weights of ResNet-18 (ResNet18_Weights.IMAGENET1K_V1, top-1 69.76 %),
# pinned by their SHA-256: the file name only carries its first 8 hex digits.
RESNET18_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
RESNET18_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


def trinet(num_classes: int = 6, width: int = 24) -> nn.Sequential:
    """Provided: the CNN of P09 (220 254 parameters with 6 classes); its last module is the head."""
    w = width
    return nn.Sequential(
        nn.Conv2d(3, w, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(),
        conv_block(w, 2 * w), conv_block(2 * w, 4 * w), conv_block(4 * w, 8 * w),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8 * w, num_classes),
    )  # fmt: skip


def download_weights(directory: str | Path) -> Path:
    """Provided: download ResNet-18's ImageNet weights once, check their SHA-256, return them."""
    directory = Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / RESNET18_URL.rsplit("/", 1)[1]
    if not path.exists():
        partial = path.with_suffix(".part")
        print(f"downloading {RESNET18_URL}")
        with urllib.request.urlopen(RESNET18_URL, timeout=60) as response:
            with open(partial, "wb") as out:
                shutil.copyfileobj(response, out, length=1 << 20)
        partial.replace(path)
    if sha256_of(path) != RESNET18_SHA256:
        raise RuntimeError(f"SHA-256 mismatch for {path}: delete it and download again")
    return path


def normalization(name: str) -> tuple[tuple, tuple]:
    """Provided: (mean, std) of the inputs: ImageNet's for pretrained weights, else TriVision's."""
    if name == "resnet18_pretrained":
        return IMAGENET_MEAN, IMAGENET_STD
    return TRIVISION_MEAN, TRIVISION_STD


def build_model(
    name: str, num_classes: int = 6, weights_path: str | Path | None = None
) -> nn.Module:
    """Build one of the three models, with a fresh head of ``num_classes`` outputs.

    - ``"trinet"``: ``trinet(num_classes)``;
    - ``"resnet18"``: torchvision's ResNet-18, random weights, ``num_classes`` outputs;
    - ``"resnet18_pretrained"``: torchvision's ResNet-18 with the ImageNet weights of the file
      ``weights_path`` (a state_dict, loaded with ``weights_only=True``), then its 1000-class
      head ``fc`` replaced by a new ``nn.Linear(512, num_classes)``: the transfer learning.

    Raises:
        ValueError: unknown ``name``, or ``"resnet18_pretrained"`` without ``weights_path``.

    Example:
        >>> build_model("resnet18", 6).fc
        Linear(in_features=512, out_features=6, bias=True)
    """
    if name == "trinet":
        return trinet(num_classes)
    if name == "resnet18":
        return resnet18(weights=None, num_classes=num_classes)
    if name == "resnet18_pretrained":
        if weights_path is None:
            raise ValueError("resnet18_pretrained needs weights_path (models.download_weights)")
        model = resnet18(weights=None)  # 1000 classes: the shape of the ImageNet weights
        model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
        model.fc = nn.Linear(model.fc.in_features, num_classes)  # the new head learns TriVision
        return model
    raise ValueError(f"unknown model {name!r}; expected trinet, resnet18 or resnet18_pretrained")


def head_parameter_names(model: nn.Module) -> list[str]:
    """Provided: names of the parameters of the head (``fc`` of a ResNet, last module of TriNet)."""
    names = [name for name, _ in model.named_parameters()]
    if any(name.startswith("fc.") for name in names):
        return [name for name in names if name.startswith("fc.")]
    last = str(len(model) - 1)  # an nn.Sequential: the head is its last module
    return [name for name in names if name.split(".")[0] == last]


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze (``trainable=False``) or unfreeze every parameter **except** the head's.

    The head (``head_parameter_names``) always keeps ``requires_grad=True``. A frozen parameter
    gets no gradient, so the optimizer leaves it unchanged. (The running statistics of the
    BatchNorm layers are buffers, not parameters: in training mode they still move.)
    """
    head = set(head_parameter_names(model))
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(trainable or name in head)


def param_groups(model: nn.Module, lr: float, backbone_lr: float) -> list[dict]:
    """Two optimizer parameter groups: the backbone at ``backbone_lr``, the head at ``lr``.

    Returns ``[{"name": "backbone", "params": [...], "lr": backbone_lr},
    {"name": "head", "params": [...], "lr": lr}]``: every parameter of the model in exactly one
    group, in the order of ``model.named_parameters()`` within each group.
    """
    head = set(head_parameter_names(model))
    backbone = [p for n, p in model.named_parameters() if n not in head]
    top = [p for n, p in model.named_parameters() if n in head]
    return [
        {"name": "backbone", "params": backbone, "lr": backbone_lr},
        {"name": "head", "params": top, "lr": lr},
    ]
