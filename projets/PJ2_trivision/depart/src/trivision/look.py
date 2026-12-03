"""Look at the training images before and after augmentation (milestone J1).

    python -m trivision.look --root /data/trivision --size 128x96 --out look.png

First row: one training image of each class, as it is in the cache; next rows: the same images
through augment_batch, three times (three draws of the generator).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from trivision.augment import augment_batch  # noqa: E402
from trivision.data import CLASSES, CachedImages, cache_path  # noqa: E402


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="/data/trivision")
    parser.add_argument("--size", default="128x96")
    parser.add_argument("--out", type=Path, default=Path("look.png"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    data = CachedImages(cache_path(args.root, args.size), "train")
    picks = torch.stack([(data.labels == k).nonzero()[0, 0] for k in range(len(CLASSES))])
    images, labels = data.images[picks], data.labels[picks]
    n = len(picks)
    generator = torch.Generator().manual_seed(args.seed)
    rows = [images] + [augment_batch(images, generator) for _ in range(3)]
    fig, axes = plt.subplots(len(rows), n, figsize=(2 * n, 1.7 * len(rows)), squeeze=False)
    for r, row in enumerate(rows):
        for c in range(n):
            axes[r, c].imshow(row[c].permute(1, 2, 0).numpy())
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(CLASSES[labels[c]], fontsize=9)
    axes[0, 0].text(-0.1, 0.5, "cache", transform=axes[0, 0].transAxes, rotation=90,
                    va="center", ha="right")  # fmt: skip
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=90)
    print(f"{args.out}: one training image per class, then 3 augmented versions of each")
    return args.out


if __name__ == "__main__":
    main()
