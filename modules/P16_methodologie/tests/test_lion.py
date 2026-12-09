"""Tests of P16.9 (katas/lion.py): the Lion optimizer.

Oracle: Algorithm 2 of Chen et al. 2023 (arXiv 2302.06675), translated line by line below
(``lion_reference``) and computed on copies of the parameters; hand-computed values; the
contract of ``torch.optim.Optimizer`` (groups, ``state_dict``, closure)."""

import pytest
import torch
from torch import nn


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def lion_reference(params, grads, momenta, lr, beta1, beta2, wd):
    """Algorithm 2 of the paper, for lists of tensors (returns new tensors)."""
    new_params, new_momenta = [], []
    for theta, g, m in zip(params, grads, momenta, strict=True):
        c = beta1 * m + (1 - beta1) * g
        new_params.append(theta - lr * (torch.sign(c) + wd * theta))
        new_momenta.append(beta2 * m + (1 - beta2) * g)
    return new_params, new_momenta


def test_first_step_by_hand(kata):
    p = nn.Parameter(torch.tensor([1.0, -2.0, 0.5, 3.0]))
    opt = kata("lion").Lion([p], lr=0.1, betas=(0.9, 0.99), weight_decay=0.0)
    p.grad = torch.tensor([0.3, -0.01, 0.0, 2.0])
    opt.step()
    want = torch.tensor([0.9, -1.9, 0.5, 2.9])  # every non-zero gradient moves by exactly lr
    if not torch.allclose(p.detach(), want, atol=1e-6):
        fail(
            f"premier pas, lr = 0.1 : attendu {[round(v, 4) for v in want.tolist()]} (un pas de "
            "lr, du signe opposé au gradient, 0 si le gradient est nul), obtenu "
            f"{[round(v, 4) for v in p.tolist()]}"
        )
    m = opt.state[p].get("exp_avg") if p in opt.state else None
    if m is None or not torch.allclose(m, 0.01 * torch.tensor([0.3, -0.01, 0.0, 2.0])):
        fail(
            f"moment après un pas : attendu state[p]['exp_avg'] = (1 - β2) · g = "
            f"{[0.003, -0.0001, 0.0, 0.02]}, obtenu {None if m is None else m.tolist()}"
        )


@pytest.mark.parametrize("wd", [0.0, 0.5])
def test_matches_algorithm_over_steps(kata, wd):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 3), nn.Tanh(), nn.Linear(3, 2))
    params = [p.detach().clone() for p in model.parameters()]
    momenta = [torch.zeros_like(p) for p in params]
    opt = kata("lion").Lion(model.parameters(), lr=0.01, betas=(0.9, 0.99), weight_decay=wd)
    for step in range(6):
        x = torch.randn(5, 4)
        opt.zero_grad()
        model(x).pow(2).mean().backward()
        grads = [p.grad.detach().clone() for p in model.parameters()]
        opt.step()
        params, momenta = lion_reference(params, grads, momenta, 0.01, 0.9, 0.99, wd)
        for (name, p), ref in zip(model.named_parameters(), params, strict=True):
            if not torch.allclose(p.detach(), ref, atol=1e-6):
                fail(
                    f"pas {step + 1} (weight_decay={wd}), {name} : attendu l'algorithme 2 du "
                    f"papier, obtenu un écart max de {(p.detach() - ref).abs().max().item():.3g} "
                    "(l'ordre des trois lignes compte)"
                )


def test_groups_have_their_own_hyperparameters(kata):
    a, b = nn.Parameter(torch.zeros(3)), nn.Parameter(torch.zeros(3))
    opt = kata("lion").Lion([{"params": [a]}, {"params": [b], "lr": 0.5}], lr=0.1)
    a.grad, b.grad = torch.ones(3), torch.ones(3)
    opt.step()
    if not (
        torch.allclose(a.detach(), torch.full((3,), -0.1))
        and torch.allclose(b.detach(), torch.full((3,), -0.5))
    ):
        fail(
            f"deux groupes (lr 0.1 et 0.5) : attendu des pas de -0.1 et -0.5, obtenu "
            f"{a.tolist()} et {b.tolist()}"
        )


def test_skips_missing_grads_and_keeps_grad(kata):
    a, b = nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(2))
    opt = kata("lion").Lion([a, b], lr=0.1, weight_decay=0.1)
    b.grad = torch.tensor([1.0, -1.0])
    before = b.grad.clone()
    opt.step()
    if not torch.equal(a.detach(), torch.ones(2)):
        fail(
            "paramètre sans gradient : attendu inchangé (pas de weight decay non plus), "
            f"obtenu {a.tolist()}"
        )
    if not torch.equal(b.grad, before):
        fail(f"step() : attendu p.grad inchangé, obtenu {b.grad.tolist()}")


def test_state_dict_resume(kata):
    lion = kata("lion").Lion
    torch.manual_seed(1)
    w = nn.Parameter(torch.randn(4))
    opt = lion([w], lr=0.05, weight_decay=0.2)
    grads = [torch.randn(4) for _ in range(5)]
    for g in grads[:3]:
        w.grad = g.clone()
        opt.step()
    saved_w, saved_state = w.detach().clone(), opt.state_dict()
    for g in grads[3:]:
        w.grad = g.clone()
        opt.step()
    w2 = nn.Parameter(saved_w.clone())
    opt2 = lion([w2], lr=0.05, weight_decay=0.2)
    opt2.load_state_dict(saved_state)
    for g in grads[3:]:
        w2.grad = g.clone()
        opt2.step()
    if not torch.allclose(w.detach(), w2.detach(), atol=1e-7):
        fail(
            "reprise par state_dict() : attendu la même trajectoire, obtenu un écart de "
            f"{(w - w2).abs().max().item():.3g} (le moment doit être dans self.state[p]['exp_avg'])"
        )


def test_closure_is_called_and_returned(kata):
    w = nn.Parameter(torch.tensor([2.0]))
    opt = kata("lion").Lion([w], lr=0.1)

    def closure():
        opt.zero_grad()
        loss = (w**2).sum()
        loss.backward()
        return loss

    loss = opt.step(closure)
    if loss is None or not torch.isclose(loss.detach(), torch.tensor(4.0)):
        fail(f"step(closure) : attendu la loss rendue par la closure (4.0), obtenu {loss}")
    if not torch.allclose(w.detach(), torch.tensor([1.9])):
        fail(f"step(closure) : attendu w = 1.9 après le pas, obtenu {w.tolist()}")


@pytest.mark.parametrize(
    "bad",
    [
        ("lr = -1", {"lr": -1.0}),
        ("betas = (0.9, 1.0)", {"betas": (0.9, 1.0)}),
        ("weight_decay = -0.1", {"weight_decay": -0.1}),
    ],
    ids=lambda bad: bad[0],
)
def test_rejects_bad_hyperparameters(kata, expect_error, bad):
    name, kwargs = bad
    lion = kata("lion").Lion
    expect_error(
        ValueError, lambda: lion([nn.Parameter(torch.ones(2))], **kwargs), f"Lion avec {name}"
    )
