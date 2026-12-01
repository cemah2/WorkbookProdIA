"""The checks of the inquiry, one by one, on the BUGGY mystery_train.py (P08 lab, step H).

Reference for the solution: run it next to mystery_train.py and your katas.
    python probe.py /data/trivision/cache_64x48.pt
"""

import math
import sys
from pathlib import Path

import mystery_train as mt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "katas"))
from initial_loss import expected_initial_loss, measure_initial_loss  # noqa: E402
from overfit_check import overfit_one_batch  # noqa: E402

config = mt.Config(cache=sys.argv[1] if len(sys.argv) > 1 else mt.Config.cache)
torch.manual_seed(config.seed)
train_loader, val_loader = mt.build_loaders(config)

# 1. look at the data as the model gets it: the labels of the first batches
for k, (_images, labels) in zip(range(3), train_loader, strict=False):
    print(f"1. batch {k}: labels {labels.tolist()}")
counts = torch.bincount(val_loader.dataset.labels, minlength=6)
print(f"   validation counts {counts.tolist()}; majority baseline "
      f"{counts.max().item() / counts.sum().item():.3f}, always class 0: "
      f"{counts[0].item() / counts.sum().item():.3f}")  # fmt: skip

# 2. the initial loss
model = mt.build_model()
train_counts = torch.bincount(train_loader.dataset.labels, minlength=6).tolist()
print(f"2. initial loss {measure_initial_loss(model, val_loader):.4f}, expected "
      f"{expected_initial_loss(train_counts):.4f} (ln 6 = {math.log(6):.4f})")  # fmt: skip

# 3. overfit one (shuffled) batch
g = torch.Generator().manual_seed(0)
pick = torch.randperm(len(train_loader.dataset), generator=g)[:32]
x = torch.stack([train_loader.dataset[i][0] for i in pick.tolist()])
y = torch.stack([train_loader.dataset[i][1] for i in pick.tolist()])
success, losses = overfit_one_batch(model, x, y, lr=1e-2, max_steps=300)
print(f"3. overfit one batch: {success} after {len(losses)} steps, loss {losses[-1]:.4f}")
model.eval()
with torch.no_grad():
    logits = model(x)
print(f"   logits: min {logits.min():.3f}, share of exact zeros "
      f"{(logits == 0).float().mean():.2f}")  # fmt: skip

# 4. the learning rate, batch after batch, during one epoch
model = mt.build_model()
optimizer, scheduler = mt.build_optimizer(model, config)
mt.train_one_epoch(model, train_loader, optimizer, scheduler)
print(f"4. learning rate after one epoch: {scheduler.get_last_lr()[0]:.2e} "
      f"(set to {config.lr}; {len(train_loader)} batches per epoch)")  # fmt: skip
