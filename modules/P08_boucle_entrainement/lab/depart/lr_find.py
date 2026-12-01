"""The learning-rate range test on Fashion-MNIST (P08 lab, step D), with YOUR kata P08.11.

python lr_find.py            # writes lr_find.png and prints the suggestion
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw into a file, no window (the VM has no screen)
import fmnist  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "katas"))  # your katas
from lr_finder import lr_range_test, suggest_lr  # noqa: E402


def main(data_root: str = "/data/fashion-mnist") -> None:
    fmnist.set_seeds(0)
    train_loader, _, _, _ = fmnist.build_loaders(data_root, batch_size=128, seed=0)
    model = fmnist.build_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lrs, losses = lr_range_test(
        model, optimizer, F.cross_entropy, train_loader, start_lr=1e-6, end_lr=10.0, num_steps=200
    )
    suggestion = suggest_lr(lrs, losses)
    k_min = min(range(len(losses)), key=losses.__getitem__)
    print(f"{len(lrs)} steps (stopped at lr {lrs[-1]:.2e}); lowest smoothed loss "
          f"{losses[k_min]:.4f} at lr {lrs[k_min]:.2e}")  # fmt: skip
    for k in range(0, len(lrs), 20):
        print(f"   lr {lrs[k]:.1e}: smoothed loss {losses[k]:.4f}")
    print(f"suggested learning rate: {suggestion:.1e}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(lrs, losses)
    ax.axvline(suggestion, linestyle="--", color="gray", label=f"suggestion {suggestion:.1e}")
    ax.set_xscale("log")
    ax.set_xlabel("learning rate (log scale)")
    ax.set_ylabel("smoothed training loss")
    ax.set_title("Learning-rate range test, Fashion-MNIST CNN, AdamW")
    ax.legend()
    fig.tight_layout()
    fig.savefig("lr_find.png", dpi=120)
    print("figure: lr_find.png")


if __name__ == "__main__":
    main(*sys.argv[1:])
