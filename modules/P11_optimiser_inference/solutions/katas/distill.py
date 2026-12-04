"""P11 · The distillation loss: a small student learns from a big teacher (P11.9).

The teacher's probabilities say more than the label: "this glass bottle looks a bit like
plastic, not at all like cardboard". Softened by a temperature T, they become targets for
the student, compared with the KL divergence (workbookIA ch. 6, §6.9), and mixed with the
usual cross-entropy on the labels (Hinton, Vinyals and Dean, 2015; P11 §4). The lab
(train_student.py) trains the small TriVision CNN with your loss.

Run the tests:
    python -m pytest modules/P11_optimiser_inference/tests/test_distill.py -q
"""

import torch
import torch.nn.functional as F


def soft_targets(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """``softmax(logits / temperature)`` along the last dimension.

    T = 1 gives the usual probabilities; a larger T flattens them (the small probabilities
    grow), T < 1 sharpens them.

    Raises:
        ValueError: if ``temperature <= 0``.
    """
    if temperature <= 0:
        raise ValueError(f"the temperature must be > 0, got {temperature}")
    return torch.softmax(logits / temperature, dim=-1)


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 4.0,
    alpha: float = 0.5,
) -> torch.Tensor:
    """``alpha * T**2 * KL(p_teacher || p_student) + (1 - alpha) * CE(student_logits, labels)``.

    - ``p_teacher = soft_targets(teacher_logits, T)`` and ``p_student = soft_targets(
      student_logits, T)``, rows of shape (N, C);
    - ``KL(p || q)`` is the sum over the classes of ``p * (log p - log q)``, then the MEAN
      over the N examples of the batch (what ``F.kl_div(..., reduction="batchmean")`` gives);
      compute ``log q`` with ``log_softmax`` (stable), never ``log(softmax(...))``;
    - the factor ``T**2`` keeps the gradient of that term at the same scale whatever T
      (Hinton et al., 2015: the gradients of the soft term shrink as ``1 / T**2``);
    - ``CE`` is the usual cross-entropy with the hard ``labels`` (N,), at temperature 1,
      mean over the batch (``F.cross_entropy``);
    - no gradient may flow into the teacher: use ``teacher_logits.detach()``.

    Returns a 0-dim tensor. ``alpha = 0`` gives the plain cross-entropy; ``alpha = 1`` only
    the soft term.

    Raises:
        ValueError: if ``temperature <= 0``, if ``alpha`` is outside [0, 1], or if the two
            logits do not have the same shape.
    """
    if not 0 <= alpha <= 1:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(f"student logits {tuple(student_logits.shape)} and teacher logits "
                         f"{tuple(teacher_logits.shape)} must have the same shape")  # fmt: skip
    p_teacher = soft_targets(teacher_logits.detach(), temperature)
    log_p_student = F.log_softmax(student_logits / temperature, dim=-1)
    soft = F.kl_div(log_p_student, p_teacher, reduction="batchmean") * temperature**2
    hard = F.cross_entropy(student_logits, labels)
    return alpha * soft + (1 - alpha) * hard
