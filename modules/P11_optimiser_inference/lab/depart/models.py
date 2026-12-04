"""The TriVision models of the P11 lab, wrapped for serving.

- the TEACHER: ResNet-18 fine-tuned in PJ2 (your ``best.pt``, or the reference solution's);
- the STUDENT: the small CNN of P09 (``trinet``, 220 254 parameters), trained by train_student.py.

A served model receives the photos as the camera sends them: uint8 pixels (N, 3, 96, 128).
``Deployable`` puts the conversion and the normalization INSIDE the model, so that the
exported file cannot be fed with the wrong preprocessing (P11 §2).

    python models.py --weights ~/trivision-train/runs/r18p-128-nofreeze/best.pt
"""

import argparse
import sys
import time
from pathlib import Path

import data
import torch
from torch import nn
from torchvision.models import resnet18

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))  # the teacher's (pretrained weights)
TRIVISION = (data.MEAN, data.STD)  # the student's (trained from scratch on TriVision)
HEIGHT, WIDTH = 96, 128


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


def trinet(num_classes: int = 6, width: int = 24) -> nn.Sequential:
    """The CNN of P09 and PJ2 (220 254 parameters with 6 classes)."""
    w = width
    return nn.Sequential(
        nn.Conv2d(3, w, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(),
        conv_block(w, 2 * w), conv_block(2 * w, 4 * w), conv_block(4 * w, 8 * w),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8 * w, num_classes),
    )  # fmt: skip


class Deployable(nn.Module):
    """uint8 images (N, 3, H, W) -> logits (N, C): conversion, normalization, then the network."""

    def __init__(self, net: nn.Module, normalization: tuple[tuple, tuple]) -> None:
        super().__init__()
        self.net = net
        mean, std = normalization
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.net((images.float() / 255 - self.mean) / self.std)


def load_state(path: str | Path) -> dict:
    """The weights of a checkpoint: PJ2's best.pt (``{"model": state_dict, ...}``) or a bare
    state_dict; read with ``weights_only=True`` (no code can run from the file, P06 §2)."""
    state = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    return state["model"] if "model" in state else state


def teacher(weights: str | Path) -> Deployable:
    """ResNet-18 with the 6-class head of PJ2 and the weights of ``weights``, in eval mode."""
    net = resnet18(num_classes=6)
    net.load_state_dict(load_state(weights))
    return Deployable(net, IMAGENET).eval()


def student(weights: str | Path | None = None) -> Deployable:
    """trinet, with the weights of ``weights`` if given (else random), in eval mode."""
    net = trinet()
    if weights is not None:
        net.load_state_dict(load_state(weights))
    return Deployable(net, TRIVISION).eval()


def load(kind: str, weights: str | Path | None) -> Deployable:
    """``"teacher"`` or ``"student"``."""
    if kind == "teacher":
        if weights is None:
            sys.exit("the teacher needs --weights (your best.pt of PJ2)")
        return teacher(weights)
    return student(weights)


def val_set(cache: str | Path) -> tuple[torch.Tensor, torch.Tensor]:
    """The 378 validation images (uint8, (378, 3, 96, 128)) and their labels."""
    part = data.CachedImages(cache, "val")
    return part.images, part.labels


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def main() -> None:
    parser = argparse.ArgumentParser(description="Load the teacher and check it on validation")
    parser.add_argument("--weights", type=Path, required=True, help="your best.pt of PJ2")
    parser.add_argument("--cache", type=Path, default=Path("/data/trivision/cache_128x96.pt"))
    args = parser.parse_args()
    model = teacher(args.weights)
    images, labels = val_set(args.cache)
    started = time.perf_counter()
    with torch.inference_mode():
        batches = [model(images[i : i + 64]).argmax(1) for i in range(0, len(images), 64)]
    predictions = torch.cat(batches)
    seconds = time.perf_counter() - started
    correct = int((predictions == labels).sum())
    print(f"teacher: ResNet-18, {count_parameters(model):,} parameters, "
          f"{torch.get_num_threads()} threads")  # fmt: skip
    print(f"validation: {correct}/{len(labels)} = {correct / len(labels):.3f} "
          f"in {seconds:.1f} s")  # fmt: skip


if __name__ == "__main__":
    main()
