"""Tests of P18.7 (the teacher of BYOL and DINO), katas/teacher.py.

Oracles: ``torch.optim.swa_utils.AveragedModel`` with ``get_ema_multi_avg_fn`` (PyTorch's
EMA), ``F.cross_entropy`` with probability targets for DINO's loss, hand-computed values."""

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def small_net() -> nn.Module:
    return nn.Sequential(nn.Linear(4, 6), nn.BatchNorm1d(6), nn.ReLU(), nn.Linear(6, 3))


def max_gap(a: nn.Module, b: nn.Module) -> float:
    return max(
        float((pa.detach() - pb.detach()).abs().max())
        for pa, pb in zip(a.parameters(), b.parameters(), strict=True)
    )


# ---------------------------------------------------------------- make_teacher


def test_make_teacher_copies_and_freezes(kata):
    torch.manual_seed(0)
    student = small_net()
    teacher = kata("teacher").make_teacher(student)
    if teacher is student or max_gap(teacher, student) != 0:
        fail(
            "attendu une copie exacte et distincte de l'élève, obtenu le même objet ou des poids "
            "différents"
        )
    if any(p.requires_grad for p in teacher.parameters()):
        fail(
            "attendu des paramètres du professeur sans gradient (requires_grad=False), obtenu "
            "des paramètres "
            "entraînables"
        )
    if not all(p.requires_grad for p in student.parameters()):
        fail("attendu un élève toujours entraînable, obtenu des paramètres de l'élève gelés")
    with torch.no_grad():
        student[0].weight.add_(1.0)
    if max_gap(teacher, student) == 0:
        fail(
            "modifier l'élève : attendu un professeur inchangé (copie profonde), obtenu un "
            "professeur "
            "modifié"
        )


# ---------------------------------------------------------------- ema_update


def test_ema_update_hand_example(kata):
    teacher, student = nn.Linear(1, 1, bias=False), nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        teacher.weight.fill_(1.0)
        student.weight.fill_(3.0)
    kata("teacher").ema_update(teacher, student, momentum=0.75)
    got = teacher.weight.item()
    if abs(got - 1.5) > 1e-6:
        fail(f"professeur 1, élève 3, m = 0,75 : attendu 0,75 × 1 + 0,25 × 3 = 1,5, obtenu {got}")
    if student.weight.item() != 3.0:
        fail(f"attendu un élève inchangé (3), obtenu {student.weight.item()}")


def test_ema_update_matches_averaged_model(kata):
    mod = kata("teacher")
    torch.manual_seed(1)
    student = small_net()
    teacher = mod.make_teacher(student)
    oracle = AveragedModel(student, multi_avg_fn=get_ema_multi_avg_fn(0.9), use_buffers=False)
    oracle.update_parameters(student)  # the first call copies the student
    optimizer = torch.optim.SGD(student.parameters(), lr=0.1)
    for _ in range(5):
        loss = student(torch.randn(8, 4)).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        mod.ema_update(teacher, student, momentum=0.9)
        oracle.update_parameters(student)
    gap = max_gap(teacher, oracle.module)
    if gap > 1e-6:
        fail(
            "cinq pas, m = 0,9 : attendu les poids d'AveragedModel (EMA de PyTorch), obtenu un "
            "écart "
            f"{gap:.2e}"
        )


@pytest.mark.parametrize(("momentum", "expected"), [(0.0, "student"), (1.0, "teacher")])
def test_ema_update_extremes(kata, momentum, expected):
    torch.manual_seed(2)
    teacher, student = small_net(), small_net()
    before = [p.detach().clone() for p in teacher.parameters()]
    kata("teacher").ema_update(teacher, student, momentum=momentum)
    target = list(student.parameters()) if expected == "student" else before
    gap = max(
        float((p.detach() - q.detach()).abs().max())
        for p, q in zip(teacher.parameters(), target, strict=True)
    )
    if gap > 1e-7:
        what = "une copie de l'élève" if expected == "student" else "un professeur inchangé"
        fail(f"m = {momentum} : attendu {what}, obtenu un écart {gap:.2e}")


def test_ema_update_copies_buffers(kata):
    torch.manual_seed(3)
    student = small_net()
    mod = kata("teacher")
    teacher = mod.make_teacher(student)
    student.train()
    student(torch.randn(16, 4) * 3 + 2)  # updates the running statistics of batch norm
    mod.ema_update(teacher, student, momentum=0.99)
    for name in ("running_mean", "running_var", "num_batches_tracked"):
        got, want = getattr(teacher[1], name), getattr(student[1], name)
        if not torch.equal(got, want):
            fail(
                f"tampon {name} de la batch norm : attendu la valeur de l'élève, obtenu "
                f"{got.tolist()}"
            )


def test_ema_update_builds_no_graph(kata):
    torch.manual_seed(4)
    mod = kata("teacher")
    student = small_net()
    teacher = mod.make_teacher(student)
    mod.ema_update(teacher, student, momentum=0.5)
    bad = [n for n, p in teacher.named_parameters() if p.grad_fn is not None or p.requires_grad]
    if bad:
        fail(
            f"attendu des paramètres du professeur hors du graphe d'autograd (mise à jour sous "
            f"torch.no_grad), obtenu {bad[:2]} avec un grad_fn"
        )


def test_ema_update_errors(kata, expect_error):
    mod = kata("teacher")
    a, b = small_net(), nn.Linear(4, 3)
    expect_error(
        ValueError, lambda: mod.ema_update(a, b, 0.9), "ema_update entre deux réseaux différents"
    )
    expect_error(ValueError, lambda: mod.ema_update(a, small_net(), 1.5), "ema_update avec m = 1,5")


# ---------------------------------------------------------------- momentum_schedule


@pytest.mark.parametrize(
    ("step", "want"),
    [(0, 0.996), (50, 0.998), (100, 1.0), (25, 1 - 0.004 * (1 + math.cos(math.pi / 4)) / 2)],
)
def test_momentum_schedule_values(kata, step, want):
    got = kata("teacher").momentum_schedule(step, 100)
    if abs(got - want) > 1e-9:
        fail(
            f"momentum_schedule({step}, 100) : attendu {want:.6f} (de 0,996 à 1 en cosinus), "
            "obtenu "
            f"{got:.6f}"
        )


def test_momentum_schedule_errors(kata, expect_error):
    schedule = kata("teacher").momentum_schedule
    expect_error(ValueError, lambda: schedule(0, 0), "momentum_schedule avec total_steps = 0")
    expect_error(ValueError, lambda: schedule(101, 100), "momentum_schedule au pas 101 sur 100")


# ---------------------------------------------------------------- DINO's loss and center


def test_dino_loss_hand_example(kata):
    ln3 = math.log(3)
    teacher_out = torch.tensor([[0.04 * ln3 + 1.0, 0.0]])
    center = torch.tensor([1.0, 0.0])
    student_out = torch.tensor([[0.1 * ln3, 0.0]])
    got = float(kata("teacher").dino_loss(student_out, teacher_out, center))
    want = -(0.75 * math.log(0.75) + 0.25 * math.log(0.25))
    if abs(got - want) > 1e-5:
        fail(
            "professeur centré [ln 3 ; 0] / 0,04 et élève [ln 3 ; 0] / 0,1 : attendu l'entropie de "
            f"(0,75 ; 0,25) = {want:.4f}, obtenu {got:.4f}"
        )


@pytest.mark.parametrize(("ts", "tt"), [(0.1, 0.04), (0.2, 0.07)])
def test_dino_loss_matches_soft_cross_entropy(kata, ts, tt):
    torch.manual_seed(5)
    s, t, c = torch.randn(6, 10), torch.randn(6, 10), torch.randn(10) * 0.3
    got = float(kata("teacher").dino_loss(s, t, c, student_temp=ts, teacher_temp=tt))
    want = float(F.cross_entropy(s / ts, F.softmax((t - c) / tt, dim=-1)))
    if abs(got - want) > 1e-5:
        fail(
            f"températures {ts} et {tt} : attendu {want:.5f} (cross-entropy de F.cross_entropy "
            f"avec des cibles en probabilités), obtenu {got:.5f}"
        )


def test_dino_loss_no_gradient_to_teacher(kata):
    torch.manual_seed(6)
    s = torch.randn(4, 5, requires_grad=True)
    t = torch.randn(4, 5, requires_grad=True)
    kata("teacher").dino_loss(s, t, torch.zeros(5)).backward()
    if s.grad is None:
        fail("attendu un gradient pour les sorties de l'élève, obtenu None")
    if t.grad is not None and float(t.grad.abs().sum()) != 0:
        fail(
            "attendu aucun gradient vers le professeur (sa distribution est détachée), obtenu "
            "un gradient "
            "non nul"
        )


def test_update_center_hand_example(kata):
    center = torch.zeros(2)
    got = kata("teacher").update_center(
        center, torch.tensor([[1.0, 2.0], [3.0, 4.0]]), momentum=0.9
    )
    want = torch.tensor([0.2, 0.3])
    if got.shape != (2,) or not torch.allclose(got, want, atol=1e-6):
        fail(
            "centre 0, sorties [[1, 2], [3, 4]], m = 0,9 : attendu [0,2 ; 0,3], obtenu "
            f"{got.tolist()}"
        )
    if not torch.equal(center, torch.zeros(2)):
        fail(
            "attendu un centre d'entrée inchangé (un nouveau tenseur est rendu), obtenu "
            f"{center.tolist()}"
        )


def test_dino_errors(kata, expect_error):
    mod = kata("teacher")
    s, t = torch.randn(4, 5), torch.randn(4, 6)
    expect_error(
        ValueError, lambda: mod.dino_loss(s, t, torch.zeros(5)), "dino_loss avec K = 5 et K = 6"
    )
    expect_error(
        ValueError,
        lambda: mod.dino_loss(s, s, torch.zeros(4)),
        "dino_loss avec un centre de taille 4",
    )
    expect_error(
        ValueError, lambda: mod.update_center(torch.zeros(5), s, 2.0), "update_center avec m = 2"
    )
