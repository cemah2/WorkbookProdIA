"""P18 lab · SimCLR's augmentations, for a whole batch at once (provided).

    python augment.py                       # draws figures/views.png: one photo per class, 4 views

Two random *views* of the same photo must stay recognizable as the same object while
looking as different as possible: that is all SimCLR learns from. The recipe follows SimCLR
(T. Chen et al., 2020, appendix A), scaled down to our 48 × 64 images:

1. random resized crop: a random rectangle covering 20 % to 100 % of the image, with an
   aspect ratio between 3/4 and 4/3, resized back to 48 × 64, then mirrored half of the time;
2. color jitter, with probability 0.8: brightness, contrast and saturation multiplied by a
   random factor in [0.6, 1.4] (SimCLR also jitters the hue; we skip it);
3. grayscale, with probability 0.2.

No blur: at 48 × 64 pixels, SimCLR's own CIFAR-10 recipe also leaves it out. Everything is
done with tensor operations on the batch (``affine_grid`` and ``grid_sample`` for the crops),
so the augmentation costs little next to the network, and runs on the GPU when the images are
there. Every random draw uses ``generator`` (on the CPU: the same seed, the same views).
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from trivision_data import normalize

GRAY = torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)  # luma weights (ITU-R BT.601)


def uniform(n: int, low: float, high: float, generator: torch.Generator) -> torch.Tensor:
    return low + (high - low) * torch.rand(n, generator=generator)


def random_resized_crop(
    x: torch.Tensor, generator: torch.Generator, scale=(0.2, 1.0), ratio=(3 / 4, 4 / 3)
) -> torch.Tensor:
    """Crop a random rectangle of each image (float, (B, C, H, W)) and resize it to (H, W)."""
    b = len(x)
    area = uniform(b, *scale, generator)  # fraction of the image area
    log_r = uniform(b, math.log(ratio[0]), math.log(ratio[1]), generator)
    r = torch.exp(log_r)
    width = torch.sqrt(area * r).clamp(max=1.0)  # fraction of the width
    height = torch.sqrt(area / r).clamp(max=1.0)  # fraction of the height
    # centers, in the coordinates of affine_grid ([-1, 1] across the image)
    cx = (2 * torch.rand(b, generator=generator) - 1) * (1 - width)
    cy = (2 * torch.rand(b, generator=generator) - 1) * (1 - height)
    flip = torch.where(torch.rand(b, generator=generator) < 0.5, -1.0, 1.0)
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0] = width * flip
    theta[:, 0, 2] = cx
    theta[:, 1, 1] = height
    theta[:, 1, 2] = cy
    grid = F.affine_grid(theta.to(x.device), list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def color_jitter(
    x: torch.Tensor, generator: torch.Generator, strength: float = 0.4, p: float = 0.8
) -> torch.Tensor:
    """Brightness, contrast and saturation jitter on images in [0, 1], with probability p."""
    b = len(x)
    shape = (b, 1, 1, 1)
    brightness = uniform(b, 1 - strength, 1 + strength, generator).view(shape).to(x.device)
    contrast = uniform(b, 1 - strength, 1 + strength, generator).view(shape).to(x.device)
    saturation = uniform(b, 1 - strength, 1 + strength, generator).view(shape).to(x.device)
    gray_weights = GRAY.to(x.device)
    y = x * brightness
    mean = (y * gray_weights).sum(dim=1, keepdim=True).mean(dim=(2, 3), keepdim=True)
    y = (y - mean) * contrast + mean
    gray = (y * gray_weights).sum(dim=1, keepdim=True)
    y = (gray + (y - gray) * saturation).clamp(0, 1)
    apply = (torch.rand(b, generator=generator) < p).view(shape).to(x.device)
    return torch.where(apply, y, x)


def random_grayscale(x: torch.Tensor, generator: torch.Generator, p: float = 0.2) -> torch.Tensor:
    gray = (x * GRAY.to(x.device)).sum(dim=1, keepdim=True).expand_as(x)
    apply = (torch.rand(len(x), generator=generator) < p).view(-1, 1, 1, 1).to(x.device)
    return torch.where(apply, gray, x)


def simclr_view(images: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """One random view of each uint8 image (B, 3, H, W), normalized for the network."""
    x = images.float() / 255
    x = random_resized_crop(x, generator)
    x = color_jitter(x, generator)
    x = random_grayscale(x, generator)
    return normalize(x)


def supervised_view(images: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """The light augmentation of supervised training: a gentle crop (60 to 100 %) and a mirror."""
    x = random_resized_crop(images.float() / 255, generator, scale=(0.6, 1.0))
    return normalize(x)


def draw_views(path: Path, data: Path, n_views: int = 4, seed: int = 0) -> None:
    import matplotlib  # noqa: PLC0415 (only this function draws)

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from trivision_data import CLASSES, MEAN, STD, load_cache  # noqa: PLC0415

    train_images, train_labels = load_cache(data)["train"]
    first = [int(torch.nonzero(train_labels == c)[0]) for c in range(len(CLASSES))]
    images = train_images[first]  # the first training photo of each class
    n_images = len(images)
    generator = torch.Generator().manual_seed(seed)
    views = [simclr_view(images, generator) * STD + MEAN for _ in range(n_views)]
    fig, axes = plt.subplots(n_images, n_views + 1, figsize=(1.6 * (n_views + 1), 1.25 * n_images))
    for i in range(n_images):
        axes[i, 0].imshow(images[i].permute(1, 2, 0))
        for j in range(n_views):
            axes[i, j + 1].imshow(views[j][i].clamp(0, 1).permute(1, 2, 0))
    axes[0, 0].set_title("original", fontsize=9)
    for j in range(n_views):
        axes[0, j + 1].set_title(f"view {j + 1}", fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    for i, name in enumerate(CLASSES):
        axes[i, 0].set_ylabel(name, fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    print(f"wrote {path}")


if __name__ == "__main__":
    import argparse

    from trivision_data import DEFAULT_DATA

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    draw_views(Path("figures/views.png"), parser.parse_args().data)
