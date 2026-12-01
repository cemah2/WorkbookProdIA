"""The checks to run before any long training (P08 lab, step C), with YOUR katas.

Needs P08.9 (initial_loss) and P08.10 (overfit_check).
    python sanity.py
"""

import math
import sys
import time
from pathlib import Path

import fmnist
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "katas"))  # your katas
from initial_loss import expected_initial_loss, measure_initial_loss  # noqa: E402
from overfit_check import overfit_one_batch  # noqa: E402


def main(data_root: str = "/data/fashion-mnist") -> None:
    fmnist.set_seeds(0)
    train_loader, val_loader, _, _ = fmnist.build_loaders(data_root, batch_size=128, seed=0)
    model = fmnist.build_model()

    counts = torch.bincount(train_loader.dataset.labels, minlength=10).tolist()
    expected = expected_initial_loss(counts)
    measured = measure_initial_loss(model, val_loader)
    print(f"1. initial loss: expected {expected:.4f} (ln 10), measured {measured:.4f} on the "
          f"{len(val_loader.dataset)} validation images")  # fmt: skip

    inputs, labels = next(iter(train_loader))
    inputs, labels = inputs[:32], labels[:32]
    started = time.perf_counter()
    success, losses = overfit_one_batch(model, inputs, labels, lr=1e-2, max_steps=300)
    seconds = time.perf_counter() - started
    verdict = "OK" if success else "FAILED"
    print(f"2. overfit one batch of 32 images: {verdict} after {len(losses)} steps "
          f"({seconds:.1f} s), loss {losses[0]:.3f} -> {losses[-1]:.4f}")  # fmt: skip
    for step in (0, 10, 20, 40, 80):
        if step < len(losses):
            print(f"   step {step:3d}: loss {losses[step]:.4f}")
    if not math.isclose(measured, expected, rel_tol=0.25):
        print("   warning: the initial loss is far from ln 10, look at the data and the model")


if __name__ == "__main__":
    main(*sys.argv[1:])
