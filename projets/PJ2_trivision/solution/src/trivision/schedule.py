"""The learning-rate schedule: a linear warmup, then a cosine decay (workbookIA §19.8)."""

import math

import torch


def lr_factor(step: int, total_steps: int, warmup_steps: int, final_factor: float = 0.0) -> float:
    """Multiplier of the peak learning rate at optimizer step ``step`` (0, 1, 2, …).

    - warmup (``step < warmup_steps``): grows linearly, ``(step + 1) / warmup_steps``, so the
      first step already learns a little and step ``warmup_steps - 1`` reaches 1;
    - then a cosine from 1 (at ``step == warmup_steps``) down to ``final_factor``, reached at
      ``step == total_steps - 1`` (the last step); ``final_factor`` after that;
    - if no step is left for the decay (``total_steps - 1 - warmup_steps <= 0``), the factor
      stays at 1 after the warmup.

    Raises:
        ValueError: if ``total_steps`` < 1, ``warmup_steps`` not in [0, total_steps),
            ``final_factor`` not in [0, 1], or ``step`` < 0.

    Example:
        >>> [round(lr_factor(s, 10, 2), 3) for s in range(10)]
        [0.5, 1.0, 1.0, 0.95, 0.812, 0.611, 0.389, 0.188, 0.05, 0.0]
    """
    if total_steps < 1 or not 0 <= warmup_steps < total_steps:
        raise ValueError(f"need total_steps >= 1 and 0 <= warmup_steps < total_steps, got "
                         f"{total_steps} and {warmup_steps}")  # fmt: skip
    if not 0 <= final_factor <= 1 or step < 0:
        raise ValueError(f"need final_factor in [0, 1] and step >= 0, got {final_factor}, {step}")
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    decay_steps = total_steps - 1 - warmup_steps
    if decay_steps <= 0:
        return 1.0
    progress = min(1.0, (step - warmup_steps) / decay_steps)
    return final_factor + (1 - final_factor) * 0.5 * (1 + math.cos(math.pi * progress))


def make_scheduler(
    optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int
) -> torch.optim.lr_scheduler.LambdaLR:
    """Provided: every parameter group follows ``lr_factor`` (times its own peak lr)."""
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, total_steps, warmup_steps)
    )


def scaled_learning_rate(base_lr: float, base_batch: int, global_batch: int, rule: str) -> float:
    """Provided (the kata P10.9): adapt a learning rate tuned for ``base_batch``."""
    if base_batch < 1 or global_batch < 1:
        raise ValueError("batch sizes must be >= 1")
    ratio = global_batch / base_batch
    factors = {"none": 1.0, "linear": ratio, "sqrt": math.sqrt(ratio)}
    if rule not in factors:
        raise ValueError(f"unknown rule {rule!r}; expected none, linear or sqrt")
    return base_lr * factors[rule]
