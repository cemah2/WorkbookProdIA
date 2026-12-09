"""Tests of P17.12 (top-k router, load-balancing loss, sparse MoE layer), katas/moe.py.

Oracles: values computed by hand on small examples; ``load_balancing_loss_func`` of
Mixtral in Hugging Face transformers, when installed; a dense loop over the tokens for the MoE
layer; spies on the experts."""

import math

import pytest
import torch
from torch import nn


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def max_gap(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().double() - b.detach().double()).abs().max())


def describe(got: torch.Tensor, want: torch.Tensor) -> str:
    if got.shape != want.shape:
        return f"la forme {tuple(got.shape)}"
    return f"un écart de {max_gap(got, want):.2e}"


def test_route_by_hand(kata):
    m = kata("moe")
    logits = torch.tensor([[0.0, 2.0, 1.0, -1.0], [3.0, 0.0, 0.0, 2.0]])
    weights, indices = m.route_top_k(logits, 2)
    if indices.tolist() != [[1, 2], [0, 3]]:
        fail(
            "top-2 : attendu les experts [[1, 2], [0, 3]] (les plus probables d'abord), obtenu "
            f"{indices.tolist()}"
        )
    want = [1 / (1 + math.exp(-1)), math.exp(-1) / (1 + math.exp(-1))]  # e^2 : e^1 renormalized
    if weights.dtype != torch.float32 or max_gap(weights[0], torch.tensor(want)) > 1e-6:
        fail(
            f"poids du token 0 : attendu {[round(w, 4) for w in want]} (les deux probabilités, "
            f"renormalisées pour faire 1), obtenu {[round(w, 4) for w in weights[0].tolist()]} "
            f"({weights.dtype})"
        )
    if indices.dtype != torch.int64:
        fail(f"indices : attendu des int64, obtenu {indices.dtype}")


def test_route_weights_sum_to_one_and_k_equals_e(kata):
    m = kata("moe")
    logits = torch.randn(50, 8)
    weights, indices = m.route_top_k(logits, 3)
    if max_gap(weights.sum(-1), torch.ones(50)) > 1e-6:
        fail("attendu des poids qui somment à 1 pour chaque token, obtenu d'autres sommes")
    if not (weights[:, :-1] >= weights[:, 1:]).all():
        fail("attendu les k experts dans l'ordre décroissant de probabilité, obtenu un autre ordre")
    w, i = m.route_top_k(logits, 8)
    if max_gap(w, torch.softmax(logits, -1).sort(-1, descending=True).values) > 1e-6:
        fail(
            "k = E : attendu exactement les probabilités du softmax, triées, obtenu d'autres poids"
        )


def test_route_rejects_bad_args(kata, expect_error):
    m = kata("moe")
    expect_error(ValueError, lambda: m.route_top_k(torch.randn(4, 3), 0), "route_top_k avec k = 0")
    expect_error(
        ValueError,
        lambda: m.route_top_k(torch.randn(4, 3), 4),
        "route_top_k avec k = 4 > 3 experts",
    )
    expect_error(
        ValueError,
        lambda: m.route_top_k(torch.randn(2, 4, 3), 1),
        "route_top_k avec des logits 3-D",
    )


def test_loss_uniform_is_k(kata):
    m = kata("moe")
    logits = torch.zeros(8, 4)
    indices = torch.tensor([[0, 1], [2, 3], [0, 1], [2, 3], [0, 1], [2, 3], [0, 1], [2, 3]])
    loss = m.load_balancing_loss(logits, indices, 4)
    if loss.dim() != 0 or abs(float(loss) - 2.0) > 1e-6:
        fail(f"probabilités et choix uniformes, k = 2 : attendu une loss de 2 (= k), obtenu {loss}")


def test_loss_by_hand(kata):
    m = kata("moe")
    logits = torch.log(torch.tensor([[0.7, 0.2, 0.1], [0.6, 0.3, 0.1]]))  # probabilities, as logits
    indices = torch.tensor([[0], [0]])  # top-1: both tokens to expert 0
    loss = m.load_balancing_loss(logits, indices, 3)
    want = 3 * (1.0 * 0.65 + 0.0 * 0.25 + 0.0 * 0.1)  # f = [1, 0, 0], P = [0.65, 0.25, 0.1]
    if abs(float(loss) - want) > 1e-5:
        fail(
            f"deux tokens tous deux vers l'expert 0 : attendu 3 × (1 × 0,65) = {want:.4f}, obtenu "
            f"{float(loss):.4f}"
        )


def test_loss_matches_mixtral(kata):
    mixtral = pytest.importorskip("transformers.models.mixtral.modeling_mixtral")
    m = kata("moe")
    torch.manual_seed(5)
    logits = torch.randn(40, 8)
    _, indices = m.route_top_k(logits, 2)
    got = m.load_balancing_loss(logits, indices, 8)
    want = mixtral.load_balancing_loss_func((logits,), num_experts=8, top_k=2)
    if abs(float(got) - float(want)) > 1e-5:
        fail(
            f"attendu la loss de Mixtral (transformers), {float(want):.6f}, obtenu {float(got):.6f}"
        )


def test_loss_gradient_through_probabilities(kata):
    m = kata("moe")
    logits = torch.randn(30, 4, requires_grad=True)
    _, indices = m.route_top_k(logits.detach(), 1)
    m.load_balancing_loss(logits, indices, 4).backward()
    if logits.grad is None or float(logits.grad.abs().sum()) == 0.0:
        fail(
            "attendu un gradient de la loss vers les logits du routeur (par les probabilités "
            "moyennes P), obtenu aucun"
        )
    counts = torch.bincount(indices.view(-1), minlength=4)
    busiest = int(counts.argmax())
    if float(logits.grad[:, busiest].mean()) <= 0:
        fail(
            "attendu que la loss pousse à baisser le logit de l'expert le plus chargé (gradient "
            "positif), obtenu l'inverse"
        )


class Scale(nn.Module):
    """An 'expert' that multiplies by a constant and records the sizes of its batches."""

    def __init__(self, c):
        super().__init__()
        self.c = c
        self.sizes: list[int] = []

    def forward(self, x):
        self.sizes.append(x.shape[0])
        return self.c * x


def test_moe_forward_matches_dense_loop(kata):
    m = kata("moe")
    torch.manual_seed(6)
    d, n_experts, k = 8, 4, 2
    router = nn.Linear(d, n_experts, bias=False).double()
    experts = nn.ModuleList(
        nn.Sequential(nn.Linear(d, 16), nn.SiLU(), nn.Linear(16, d)).double()
        for _ in range(n_experts)
    )
    x = torch.randn(25, d, dtype=torch.float64)
    y, logits = m.moe_forward(x, router, experts, k)
    weights, indices = m.route_top_k(router(x), k)
    want = torch.stack(
        [
            sum(
                weights[n, j].double() * experts[int(indices[n, j])](x[n : n + 1])[0]
                for j in range(k)
            )
            for n in range(25)
        ]
    )
    if y.shape != x.shape or y.dtype != x.dtype or max_gap(y, want) > 1e-6:
        fail(
            "attendu y[n] = somme des poids × sorties des k experts choisis (forme et dtype de "
            f"x), obtenu {describe(y, want)} ({y.dtype})"
        )
    if logits.shape != (25, n_experts) or max_gap(logits, router(x)) > 1e-12:
        fail("attendu les logits du routeur (25, 4) en seconde sortie, obtenu autre chose")


def test_moe_experts_called_once_on_their_tokens(kata):
    m = kata("moe")
    router = nn.Linear(2, 3, bias=False)
    with torch.no_grad():
        router.weight.copy_(torch.tensor([[10.0, 0.0], [0.0, 10.0], [-10.0, -10.0]]))
    experts = nn.ModuleList([Scale(1.0), Scale(2.0), Scale(3.0)])
    x = torch.tensor(
        [[1.0, 0.0], [1.0, 0.1], [0.0, 1.0], [2.0, 0.0]]
    )  # 3 tokens to expert 0, 1 to expert 1
    y, _ = m.moe_forward(x, router, experts, 1)
    sizes = [e.sizes for e in experts]
    if sizes != [[3], [1], []]:
        fail(
            "top-1, 3 tokens vers l'expert 0 et 1 vers l'expert 1 : attendu un appel par expert "
            "sur ses seuls "
            "tokens, et aucun pour l'expert 2, soit des tailles de batch [[3], [1], []] ; obtenu "
            f"{sizes}"
        )
    if max_gap(y, torch.tensor([[1.0, 0.0], [1.0, 0.1], [0.0, 2.0], [2.0, 0.0]])) > 1e-4:
        fail(
            "attendu chaque token multiplié par la constante de son expert (poids 1 en top-1), "
            f"obtenu {y.tolist()}"
        )


def test_moe_top2_each_expert_called_once(kata):
    m = kata("moe")
    torch.manual_seed(8)
    router = nn.Linear(4, 3, bias=False)
    experts = nn.ModuleList([Scale(1.0), Scale(2.0), Scale(3.0)])
    x = torch.randn(10, 4)
    m.moe_forward(x, router, experts, 2)
    _, indices = m.route_top_k(router(x), 2)
    want = [[int((indices == e).sum())] if int((indices == e).sum()) else [] for e in range(3)]
    sizes = [e.sizes for e in experts]
    if sizes != want:
        fail(
            "top-2, 10 tokens : attendu un seul appel par expert, sur tous les tokens qui l'ont "
            f"choisi en premier ou en second choix, soit des tailles de batch {want} ; obtenu "
            f"{sizes}"
        )


def test_moe_low_precision(kata):
    m = kata("moe")
    torch.manual_seed(9)
    router = nn.Linear(8, 4, bias=False).to(torch.bfloat16)
    experts = nn.ModuleList(nn.Linear(8, 8).to(torch.bfloat16) for _ in range(4))
    x = torch.randn(6, 8).to(torch.bfloat16)
    weights, _ = m.route_top_k(router(x), 2)
    if weights.dtype != torch.float32:
        fail(f"logits bfloat16 : attendu des poids de routage float32, obtenu {weights.dtype}")
    y, _ = m.moe_forward(x, router, experts, 2)
    if y.dtype != torch.bfloat16:
        fail(f"tokens bfloat16 : attendu une sortie bfloat16 (le dtype de x), obtenu {y.dtype}")


def test_loss_rejects_bad_args(kata, expect_error):
    m = kata("moe")
    expect_error(
        ValueError,
        lambda: m.load_balancing_loss(torch.randn(4, 3), torch.zeros(4, 1, dtype=torch.long), 5),
        "load_balancing_loss avec 3 colonnes de logits pour 5 experts",
    )
    expect_error(
        ValueError,
        lambda: m.load_balancing_loss(torch.randn(4, 3), torch.full((4, 1), 3), 3),
        "load_balancing_loss avec un indice d'expert 3 sur 3 experts",
    )
