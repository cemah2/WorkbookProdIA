"""Look at a training batch exactly as the model receives it (P08 lab, step B).

python look.py            # writes batch.png: 32 images with their labels
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import fmnist  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="/data/fashion-mnist")
    args = parser.parse_args()
    fmnist.set_seeds(0)
    train_loader, _, _, _ = fmnist.build_loaders(args.data_root, batch_size=128, seed=0)
    inputs, labels = next(iter(train_loader))  # the first batch, as the model sees it
    print(f"inputs {tuple(inputs.shape)} {inputs.dtype}, mean {inputs.mean():.3f}, std "
          f"{inputs.std():.3f}, min {inputs.min():.3f}, max {inputs.max():.3f}")  # fmt: skip
    print(f"labels {tuple(labels.shape)} {labels.dtype}, counts per class in this batch: "
          f"{torch.bincount(labels, minlength=10).tolist()}")  # fmt: skip
    images = inputs[:32, 0] * fmnist.STD + fmnist.MEAN  # undo the normalization to display
    fig, axes = plt.subplots(4, 8, figsize=(12, 7))
    for ax, image, label in zip(axes.flat, images, labels[:32], strict=True):
        ax.imshow(image, cmap="gray_r", vmin=0, vmax=1)
        ax.set_title(fmnist.CLASSES[label], fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig("batch.png", dpi=100)
    print("figure: batch.png")


if __name__ == "__main__":
    main()
