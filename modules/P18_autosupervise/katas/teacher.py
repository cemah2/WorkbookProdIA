"""P18.7 · The teacher of BYOL and DINO: a moving average of the student, and DINO's loss
with centering and sharpening.

Kata: replace each ``raise NotImplementedError`` with your code.
"""

from __future__ import annotations

import copy  # noqa: F401 (you will need it)
import math  # noqa: F401 (you will need it)

import torch
import torch.nn.functional as F  # noqa: F401 (you will need it)
from torch import nn


def make_teacher(student: nn.Module) -> nn.Module:
    """A teacher that starts as an exact, independent copy of the student.

    Returns:
        A deep copy of ``student`` whose parameters all have ``requires_grad=False``: no
        optimizer ever updates the teacher, only ``ema_update`` does. Changing the student
        afterwards does not change the teacher.
    """
    raise NotImplementedError("P18.7")


@torch.no_grad()
def ema_update(teacher: nn.Module, student: nn.Module, momentum: float) -> None:
    """One step of the exponential moving average (EMA), in place.

    For every parameter: ``teacher = momentum * teacher + (1 - momentum) * student``.
    Buffers (the running statistics of batch norm, for example) are copied from the student.

    Args:
        teacher: the teacher, modified in place.
        student: the student, read only.
        momentum: m in [0, 1]; 0 copies the student, 1 leaves the teacher unchanged.

    Raises:
        ValueError: if momentum is outside [0, 1], or if the two networks do not have the
            same parameter names, or the same buffer names, with the same shapes.
    """
    raise NotImplementedError("P18.7")


def momentum_schedule(
    step: int, total_steps: int, base: float = 0.996, final: float = 1.0
) -> float:
    """The momentum of the teacher at a given step: from ``base`` to ``final`` along a cosine.

    ``final - (final - base) * (cos(pi * step / total_steps) + 1) / 2``: ``base`` at step 0,
    ``final`` at the last step (BYOL and DINO use 0.996 then 1).

    Raises:
        ValueError: if total_steps < 1, or if step is outside [0, total_steps].
    """
    raise NotImplementedError("P18.7")


def dino_loss(
    student_out: torch.Tensor,
    teacher_out: torch.Tensor,
    center: torch.Tensor,
    student_temp: float = 0.1,
    teacher_temp: float = 0.04,
) -> torch.Tensor:
    """DINO's loss for one pair of views: the student matches the centered, sharpened teacher.

    Args:
        student_out: the student's outputs (logits over K "prototypes"), shape (B, K).
        teacher_out: the teacher's outputs for another view of the same images, shape (B, K).
        center: the running mean of the teacher's outputs, shape (K,).
        student_temp: the student's temperature.
        teacher_temp: the teacher's temperature, lower than the student's (sharpening).

    Returns:
        A scalar tensor: the mean over the B images of the cross-entropy
        ``-sum_k p_t[k] * log p_s[k]``, with ``p_t = softmax((teacher_out - center) /
        teacher_temp)`` and ``p_s = softmax(student_out / student_temp)``. No gradient flows
        into the teacher: p_t is detached.

    Raises:
        ValueError: if the outputs do not have the same shape (B, K), if center is not of
            shape (K,), or if a temperature is not positive.
    """
    raise NotImplementedError("P18.7")


@torch.no_grad()
def update_center(
    center: torch.Tensor, teacher_out: torch.Tensor, momentum: float = 0.9
) -> torch.Tensor:
    """The new center: ``momentum * center + (1 - momentum) * mean of teacher_out over the batch``.

    Args:
        center: the current center, shape (K,); not modified.
        teacher_out: the teacher's outputs of the batch, shape (B, K).
        momentum: in [0, 1].

    Returns:
        A new tensor of shape (K,), without gradient history.

    Raises:
        ValueError: if momentum is outside [0, 1] or the shapes do not match.
    """
    raise NotImplementedError("P18.7")
