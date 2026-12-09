"""Tests of P17.2 (RMSNorm) and P17.3 (SwiGLU), katas/layers.py.

Oracles: ``torch.nn.RMSNorm`` (PyTorch 2.11) and the formula of the docstrings, computed in
float64; ``LlamaRMSNorm`` and ``LlamaMLP`` of Hugging Face transformers, when installed."""

import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def max_gap(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().double() - b.detach().double()).abs().max())


def describe(got: torch.Tensor, want: torch.Tensor) -> str:
    if got.shape != want.shape:
        return f"la forme {tuple(got.shape)}"
    return f"un écart de {max_gap(got, want):.2e}"


# ---------------------------------------------------------------- P17.2 · RMSNorm


def test_rmsnorm_hand_example(kata):
    norm = kata("layers").RMSNorm(2)
    got = norm(torch.tensor([3.0, 4.0]))
    want = torch.tensor([3.0, 4.0]) / math.sqrt(12.5 + 1e-6)
    if not torch.allclose(got, want, atol=1e-6):
        fail(
            f"RMSNorm(2)([3, 4]) : attendu {[round(x, 4) for x in want.tolist()]} (diviser par la "
            f"racine de la moyenne des carrés, 12,5), obtenu {[round(x, 4) for x in got.tolist()]}"
        )


@pytest.mark.parametrize("shape", [(5, 16), (2, 3, 8)])
@pytest.mark.parametrize("eps", [1e-6, 1e-2])
def test_rmsnorm_matches_torch(kata, shape, eps):
    torch.manual_seed(0)
    mine = kata("layers").RMSNorm(shape[-1], eps=eps)
    ref = nn.RMSNorm(shape[-1], eps=eps)
    with torch.no_grad():
        w = torch.randn(shape[-1])
        mine.weight.copy_(w)
        ref.weight.copy_(w)
    x = torch.randn(*shape) * 3
    got, want = mine(x), ref(x)
    if got.shape != want.shape or max_gap(got, want) > 1e-5:
        fail(
            f"forme {shape}, eps = {eps} : attendu la sortie de torch.nn.RMSNorm, obtenu un écart "
            f"maximal de {max_gap(got, want) if got.shape == want.shape else tuple(got.shape)}"
        )


def test_rmsnorm_parameter_and_gradients(kata):
    mine = kata("layers").RMSNorm(6)
    params = dict(mine.named_parameters())
    if list(params) != ["weight"] or params["weight"].shape != (6,):
        fail(
            "paramètres : attendu un seul, 'weight' de forme (6,), obtenu "
            f"{[(n, tuple(p.shape)) for n, p in params.items()]}"
        )
    if not torch.equal(params["weight"].detach(), torch.ones(6)):
        fail(f"initialisation : attendu weight = 1, obtenu {params['weight'].tolist()}")
    ref = nn.RMSNorm(6, eps=1e-6)
    x = torch.randn(4, 6, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_(True)
    (mine(x) ** 2).sum().backward()
    (ref(x_ref) ** 2).sum().backward()
    if max_gap(x.grad, x_ref.grad) > 1e-5 or max_gap(mine.weight.grad, ref.weight.grad) > 1e-5:
        fail("gradients : attendu ceux de torch.nn.RMSNorm (entrée et weight), obtenu un écart")


def test_rmsnorm_low_precision(kata):
    torch.manual_seed(1)
    mine = kata("layers").RMSNorm(64)
    with torch.no_grad():
        mine.weight.copy_(torch.rand(64) + 0.5)
    x = torch.randn(8, 64).to(torch.bfloat16)
    got = mine(x)  # float32 weight, bfloat16 input
    if got.dtype != torch.bfloat16:
        fail(
            "entrée bfloat16, weight float32 : attendu une sortie bfloat16 (le dtype de x), "
            f"obtenu {got.dtype}"
        )
    mine = mine.to(torch.bfloat16)  # the whole model in bfloat16, as for a large model
    xf = x.float()
    want = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(
        torch.bfloat16
    ) * mine.weight
    got = mine(x)
    if max_gap(got, want) > 1e-6:
        fail(
            "entrée et weight en bfloat16 : attendu la normalisation calculée en float32, "
            "convertie en "
            f"bfloat16, puis multipliée par weight ; obtenu un écart de {max_gap(got, want):.4f}"
        )


def test_rmsnorm_scale_invariance(kata):
    norm = kata("layers").RMSNorm(8, eps=0.0)
    x = torch.randn(3, 8, dtype=torch.float64)
    norm = norm.double()
    gap = max_gap(norm(x), norm(7.5 * x))
    if gap > 1e-12:
        fail(
            "RMSNorm(c·x) avec eps = 0 : attendu la même sortie que RMSNorm(x), obtenu un écart "
            f"de {gap:.2e}"
        )


def test_rmsnorm_matches_llama(kata):
    llama = pytest.importorskip("transformers.models.llama.modeling_llama")
    mine = kata("layers").RMSNorm(32, eps=1e-5)
    ref = llama.LlamaRMSNorm(32, eps=1e-5)
    with torch.no_grad():
        w = torch.randn(32)
        mine.weight.copy_(w)
        ref.weight.copy_(w)
    x = torch.randn(2, 5, 32)
    if max_gap(mine(x), ref(x)) > 1e-6:
        fail(
            "float32 : attendu la sortie de LlamaRMSNorm (transformers), obtenu un écart de "
            f"{max_gap(mine(x), ref(x)):.2e}"
        )
    mine, ref = mine.to(torch.bfloat16), ref.to(torch.bfloat16)
    x = x.to(torch.bfloat16)
    if max_gap(mine(x), ref(x)) > 1e-6:
        fail(
            "bfloat16 : attendu la sortie de LlamaRMSNorm (transformers), obtenu un écart de "
            f"{max_gap(mine(x), ref(x)):.2e}"
        )


def test_rmsnorm_does_not_call_torch(kata, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("torch.nn.RMSNorm et F.rms_norm sont interdits dans ce kata")

    monkeypatch.setattr(F, "rms_norm", refuse)
    monkeypatch.setattr(nn.RMSNorm, "forward", refuse)
    try:
        kata("layers").RMSNorm(4)(torch.randn(2, 4))
    except AssertionError as error:
        fail(f"attendu une normalisation écrite à la main, obtenu : {error}")


def test_rmsnorm_rejects_bad_args(kata, expect_error):
    cls = kata("layers").RMSNorm
    expect_error(ValueError, lambda: cls(0), "RMSNorm(0)")
    expect_error(ValueError, lambda: cls(4, eps=-1.0), "RMSNorm(4, eps=-1)")


# ---------------------------------------------------------------- P17.3 · SwiGLU


@pytest.mark.parametrize(
    "args, want",
    [
        ((4096,), 11008),
        ((4096, 1024, 1.3), 14336),
        ((256, 32), 704),
        ((768, 256), 2048),
        ((100, 1), 266),
    ],
)
def test_swiglu_hidden_dim(kata, args, want):
    got = kata("layers").swiglu_hidden_dim(*args)
    if got != want:
        fail(f"swiglu_hidden_dim{args} : attendu {want}, obtenu {got}")


def test_swiglu_hidden_dim_rejects_bad_args(kata, expect_error):
    f = kata("layers").swiglu_hidden_dim
    expect_error(ValueError, lambda: f(0), "swiglu_hidden_dim(0)")
    expect_error(ValueError, lambda: f(64, 0), "swiglu_hidden_dim(64, multiple_of=0)")


def test_swiglu_structure(kata):
    mlp = kata("layers").SwiGLU(16, 40)
    names = {n: tuple(p.shape) for n, p in mlp.named_parameters()}
    want = {"w1.weight": (40, 16), "w3.weight": (40, 16), "w2.weight": (16, 40)}
    if names != want:
        fail(f"paramètres : attendu {want} (trois nn.Linear sans biais), obtenu {names}")


def test_swiglu_formula(kata):
    torch.manual_seed(2)
    mlp = kata("layers").SwiGLU(12, 30).double()
    x = torch.randn(3, 7, 12, dtype=torch.float64)
    w1, w3, w2 = mlp.w1.weight, mlp.w3.weight, mlp.w2.weight
    want = (F.silu(x @ w1.T) * (x @ w3.T)) @ w2.T
    got = mlp(x)
    if got.shape != want.shape or max_gap(got, want) > 1e-12:
        fail(
            "SwiGLU : attendu w2(silu(w1(x)) * w3(x)) (la porte est w1, passée dans SiLU), "
            f"obtenu {describe(got, want)}"
        )


def test_swiglu_matches_llama_mlp(kata):
    transformers = pytest.importorskip("transformers")
    llama = pytest.importorskip("transformers.models.llama.modeling_llama")
    mlp = kata("layers").SwiGLU(16, 48)
    ref = llama.LlamaMLP(
        transformers.LlamaConfig(
            hidden_size=16, intermediate_size=48, num_attention_heads=2, num_key_value_heads=2
        )
    )
    with torch.no_grad():
        ref.gate_proj.weight.copy_(mlp.w1.weight)
        ref.up_proj.weight.copy_(mlp.w3.weight)
        ref.down_proj.weight.copy_(mlp.w2.weight)
    x = torch.randn(4, 16)
    if max_gap(mlp(x), ref(x)) > 1e-6:
        fail(
            "attendu la sortie de LlamaMLP (gate_proj = w1, up_proj = w3, down_proj = w2), obtenu "
            f"un écart de {max_gap(mlp(x), ref(x)):.2e}"
        )
