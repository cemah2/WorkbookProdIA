"""Contract of train_one_epoch and evaluate (milestone J2)."""

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from trivision.data import CachedImages
from trivision.loop import evaluate, train_one_epoch
from trivision.models import build_model
from trivision.schedule import make_scheduler

MEAN, STD = (0.5, 0.5, 0.5), (0.25, 0.25, 0.25)
CPU = torch.device("cpu")


def setup(tiny_root, epochs=1):
    torch.manual_seed(0)
    data = CachedImages(tiny_root / "cache_32x24.pt", "train")
    loader = DataLoader(data, batch_size=8, shuffle=False, drop_last=True)
    model = build_model("trinet", 6)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    scheduler = make_scheduler(optimizer, total_steps=epochs * len(loader), warmup_steps=0)
    return model, loader, optimizer, scheduler


def run(model, loader, optimizer, scheduler, **kwargs):
    return train_one_epoch(model, loader, optimizer, scheduler, device=CPU, mean=MEAN, std=STD,
                           loss_fn=nn.CrossEntropyLoss(), **kwargs)  # fmt: skip


def test_one_epoch_learns_and_reports(tiny_root):
    model, loader, optimizer, scheduler = setup(tiny_root, epochs=6)
    first = run(model, loader, optimizer, scheduler)
    for _ in range(5):
        last = run(model, loader, optimizer, scheduler)
    assert set(first) >= {"loss", "accuracy", "images", "steps", "data_seconds", "compute_seconds"}
    assert (first["images"], first["steps"]) == (48, 6)
    assert last["loss"] < first["loss"], f"the loss should fall: {first} then {last}"
    assert first["compute_seconds"] > 0 and first["data_seconds"] >= 0


def test_scheduler_steps_after_every_batch(tiny_root):
    model, loader, optimizer, scheduler = setup(tiny_root)
    model.eval()  # as evaluate() leaves it: train_one_epoch must switch it back
    run(model, loader, optimizer, scheduler)
    assert model.training, "train_one_epoch must put the model in training mode (model.train())"
    assert scheduler.last_epoch == len(loader), "scheduler.step() after each of the 6 batches"


def test_augmentation_uses_the_generator(tiny_root):
    results = []
    for seed in (0, 0, 1):
        model, loader, optimizer, scheduler = setup(tiny_root)
        run(model, loader, optimizer, scheduler, generator=torch.Generator().manual_seed(seed))
        results.append(model[-1].weight.detach().clone())
    assert torch.equal(results[0], results[1]), "same generator seed: same training"
    assert not torch.equal(results[0], results[2]), "another seed: other augmented batches"


def test_evaluate(tiny_root):
    model, loader, optimizer, scheduler = setup(tiny_root)
    run(model, loader, optimizer, scheduler)
    data = CachedImages(tiny_root / "cache_32x24.pt", "val")
    stats_before = model[1].running_mean.clone()
    result = evaluate(model, DataLoader(data, batch_size=5), device=CPU, mean=MEAN, std=STD)
    assert torch.equal(model[1].running_mean, stats_before), (
        "BatchNorm statistics changed: evaluate must use model.eval()"
    )
    assert not model.training, "evaluate leaves the model in eval mode"
    assert torch.equal(result["targets"], data.labels), "targets in the order of the loader"
    expected = (result["predictions"] == data.labels).float().mean().item()
    assert result["accuracy"] == pytest.approx(expected)
    with torch.no_grad():
        logits = model((data.images.float() / 255 - 0.5) / 0.25)
    assert result["loss"] == pytest.approx(nn.functional.cross_entropy(logits, data.labels).item(),
                                           rel=1e-5)  # fmt: skip
