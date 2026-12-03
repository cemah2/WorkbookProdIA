"""One epoch of training, one evaluation: the heart of the training loop (P08 §1, P09 §2-3)."""

import time
from collections.abc import Callable, Iterable

import torch
import torch.nn.functional as F
from torch import nn

from trivision.augment import augment_batch
from trivision.data import normalize


def train_one_epoch(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    device: torch.device,
    mean: tuple,
    std: tuple,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    generator: torch.Generator | None = None,
    scaler: torch.amp.GradScaler | None = None,
    amp: bool = False,
    channels_last: bool = False,
) -> dict[str, float]:
    """Train ``model`` for one pass over ``loader``; ``scheduler.step()`` after EVERY batch.

    The model is first put in training mode (``model.train()``: BatchNorm uses the statistics of
    the batch; ``evaluate`` leaves the model in eval mode). Then, for each batch of uint8 images
    (N, 3, H, W) and labels (N,):
    1. if ``generator`` is given, ``augment_batch(images, generator)`` (on the CPU);
    2. move to ``device``, ``normalize`` with ``mean``/``std``; ``channels_last`` memory format
       if asked;
    3. forward under ``torch.autocast(device.type, dtype=torch.float16, enabled=amp)``, loss by
       ``loss_fn(logits, labels)``;
    4. ``optimizer.zero_grad(set_to_none=True)``, backward, ``optimizer.step()`` (through
       ``scaler`` when given: ``scale(loss).backward()``, ``scaler.step``, ``scaler.update``),
       then ``scheduler.step()``.

    Returns:
        ``{"loss": mean loss per image, "accuracy": share of correct predictions (training
        mode), "images": images seen, "steps": batches, "data_seconds": time spent waiting for
        and preparing batches (steps 1-2), "compute_seconds": time of steps 3-4}``.
    """
    model.train()
    loss_sum, correct, seen, steps = 0.0, 0, 0, 0
    data_seconds = compute_seconds = 0.0
    clock = time.perf_counter()
    for images, labels in loader:
        if generator is not None:
            images = augment_batch(images, generator)
        x = normalize(images.to(device, non_blocking=True), mean, std)
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        y = labels.to(device, non_blocking=True)
        ready = time.perf_counter()
        data_seconds += ready - clock

        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = model(x)
            loss = loss_fn(logits, y)
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        scheduler.step()

        n = len(y)
        loss_sum += loss.item() * n  # .item() waits for the device: the step is finished
        correct += (logits.argmax(dim=1) == y).sum().item()
        seen += n
        steps += 1
        clock = time.perf_counter()
        compute_seconds += clock - ready
    if seen == 0:
        raise ValueError("the loader gave no batch (fewer images than one batch?)")
    return {
        "loss": loss_sum / seen,
        "accuracy": correct / seen,
        "images": seen,
        "steps": steps,
        "data_seconds": data_seconds,
        "compute_seconds": compute_seconds,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device,
    mean: tuple,
    std: tuple,
    channels_last: bool = False,
) -> dict:
    """Evaluate ``model`` on every batch of ``loader``: ``model.eval()`` first (the model stays in
    eval mode afterwards), no gradient.

    Returns ``{"loss": mean cross-entropy per image (no label smoothing), "accuracy": float,
    "predictions": int64 tensor (N,) on the CPU, "targets": int64 tensor (N,) on the CPU}``,
    in the order of the loader.
    """
    model.eval()
    loss_sum, predictions, targets = 0.0, [], []
    for images, labels in loader:
        x = normalize(images.to(device, non_blocking=True), mean, std)
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        y = labels.to(device, non_blocking=True)
        logits = model(x)
        loss_sum += F.cross_entropy(logits.float(), y, reduction="sum").item()
        predictions.append(logits.argmax(dim=1).cpu())
        targets.append(labels.cpu())
    if not targets:
        raise ValueError("the loader gave no batch")
    p, t = torch.cat(predictions), torch.cat(targets)
    return {
        "loss": loss_sum / len(t),
        "accuracy": (p == t).double().mean().item(),
        "predictions": p,
        "targets": t,
    }
