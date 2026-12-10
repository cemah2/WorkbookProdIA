"""P18.7 · The teacher of BYOL and DINO: a moving average of the student, and DINO's loss
with centering and sharpening.

Reference solution.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn


def make_teacher(student: nn.Module) -> nn.Module:
    """A teacher that starts as an exact, independent copy of the student.

    Returns:
        A deep copy of ``student`` whose parameters all have ``requires_grad=False``: no
        optimizer ever updates the teacher, only ``ema_update`` does. Changing the student
        afterwards does not change the teacher.
    """
    teacher = copy.deepcopy(student)
    teacher.requires_grad_(False)
    return teacher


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
    if not 0.0 <= momentum <= 1.0:
        raise ValueError(f"momentum must be in [0, 1], got {momentum}")
    pairs = []
    for kind, t_items, s_items in (
        ("parameters", teacher.named_parameters(), student.named_parameters()),
        ("buffers", teacher.named_buffers(), student.named_buffers()),
    ):
        t_dict, s_dict = dict(t_items), dict(s_items)
        if t_dict.keys() != s_dict.keys() or any(
            t_dict[k].shape != s_dict[k].shape for k in t_dict
        ):
            raise ValueError(f"teacher and student must have the same {kind} (names and shapes)")
        pairs.append((t_dict, s_dict))
    params_t, params_s = pairs[0]
    for name, p_t in params_t.items():
        p_t.lerp_(params_s[name], 1.0 - momentum)  # p_t + (1 - m) (p_s - p_t)
    buffers_t, buffers_s = pairs[1]
    for name, b_t in buffers_t.items():
        b_t.copy_(buffers_s[name])


def momentum_schedule(
    step: int, total_steps: int, base: float = 0.996, final: float = 1.0
) -> float:
    """The momentum of the teacher at a given step: from ``base`` to ``final`` along a cosine.

    ``final - (final - base) * (cos(pi * step / total_steps) + 1) / 2``: ``base`` at step 0,
    ``final`` at the last step (BYOL and DINO use 0.996 then 1).

    Raises:
        ValueError: if total_steps < 1, or if step is outside [0, total_steps].
    """
    if total_steps < 1:
        raise ValueError(f"total_steps must be at least 1, got {total_steps}")
    if not 0 <= step <= total_steps:
        raise ValueError(f"step must be in [0, {total_steps}], got {step}")
    return final - (final - base) * (math.cos(math.pi * step / total_steps) + 1) / 2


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
    if student_out.ndim != 2 or student_out.shape != teacher_out.shape:
        raise ValueError(
            f"student_out and teacher_out must have the same shape (B, K), got "
            f"{tuple(student_out.shape)} and {tuple(teacher_out.shape)}"
        )
    if center.shape != student_out.shape[1:]:
        raise ValueError(
            f"center must have shape ({student_out.shape[1]},), got {tuple(center.shape)}"
        )
    if student_temp <= 0 or teacher_temp <= 0:
        raise ValueError(f"temperatures must be positive, got {student_temp}, {teacher_temp}")
    p_teacher = F.softmax((teacher_out - center) / teacher_temp, dim=-1).detach()
    log_p_student = F.log_softmax(student_out / student_temp, dim=-1)
    return -(p_teacher * log_p_student).sum(dim=-1).mean()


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
    if not 0.0 <= momentum <= 1.0:
        raise ValueError(f"momentum must be in [0, 1], got {momentum}")
    if teacher_out.ndim != 2 or center.shape != teacher_out.shape[1:]:
        raise ValueError(
            f"expected center (K,) and teacher_out (B, K), got {tuple(center.shape)} and "
            f"{tuple(teacher_out.shape)}"
        )
    return momentum * center + (1.0 - momentum) * teacher_out.detach().mean(dim=0)
