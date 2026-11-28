"""Tests of P07.13 (modules/P07_pytorch_capot/katas/inplace_bug.py): in-place operations.

Oracles: torch.softmax, and the same gate written with torch.where."""

import pytest
import torch


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def backward_or_fail(out, upstream, what):
    try:
        (out * upstream).sum().backward()
    except RuntimeError as error:
        fail(
            f"{what} : attendu une passe arrière sans erreur, obtenu "
            f"RuntimeError: {str(error).splitlines()[0][:160]}"
        )


def test_softmax_values_and_backward(kata):
    softmax_rows = kata("inplace_bug").softmax_rows
    z = torch.tensor([[1.0, 2.0, 3.0], [1000.0, 1000.0, 1001.0]], requires_grad=True)
    got, expected = softmax_rows(z), torch.softmax(z, dim=1)
    if not torch.allclose(got, expected, atol=1e-6):
        fail(f"softmax_rows : attendu {expected.tolist()}, obtenu {got.tolist()}")
    torch.manual_seed(0)
    z = torch.randn(4, 5, requires_grad=True)
    upstream = torch.randn(4, 5)
    before = z.detach().clone()
    backward_or_fail(softmax_rows(z), upstream, "softmax_rows puis backward()")
    mine = z.grad.clone()
    z.grad = None
    (torch.softmax(z, dim=1) * upstream).sum().backward()
    if not torch.allclose(mine, z.grad, atol=1e-6):
        fail(
            f"gradient de softmax_rows : attendu {z.grad[0].tolist()}…, obtenu {mine[0].tolist()}…"
        )
    if not torch.equal(z.detach(), before):
        fail("softmax_rows a modifié son entrée z : attendu z inchangé")


def test_sparse_gate_values_and_backward(kata):
    sparse_gate = kata("inplace_bug").sparse_gate
    x = torch.tensor([-2.0, -0.1, 0.0, 0.3, 2.0], requires_grad=True)
    out = sparse_gate(x, 0.5)
    s = torch.sigmoid(x.detach())
    expected = torch.where(s < 0.5, torch.zeros_like(s), s)
    if not torch.allclose(out.detach(), expected):
        fail(f"sparse_gate : attendu {expected.tolist()}, obtenu {out.detach().tolist()}")
    backward_or_fail(out, torch.ones(5), "sparse_gate puis backward()")
    grad = torch.where(s < 0.5, torch.zeros_like(s), s * (1 - s))
    if not torch.allclose(x.grad, grad, atol=1e-6):
        fail(f"gradient de sparse_gate : attendu {grad.tolist()}, obtenu {x.grad.tolist()}")
