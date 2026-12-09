"""Tests of P17.5 (RoPE), katas/rope.py.

Oracles: the rotation written with complex numbers (pair i = x[i] + j·x[i + d/2], multiplied by
e^{j·p·θ_i}), computed in float64; ``LlamaRotaryEmbedding`` and ``apply_rotary_pos_emb`` of
Hugging Face transformers, when installed; and the properties of a rotation."""

import pytest
import torch


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def max_gap(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().double() - b.detach().double()).abs().max())


def describe(got: torch.Tensor, want: torch.Tensor) -> str:
    if got.shape != want.shape:
        return f"la forme {tuple(got.shape)}"
    return f"un écart de {max_gap(got, want):.2e}"


def complex_rope(x: torch.Tensor, positions: torch.Tensor, base: float) -> torch.Tensor:
    """The same rotation, with complex numbers, in float64."""
    d = x.shape[-1]
    half = d // 2
    theta = base ** (-torch.arange(half, dtype=torch.float64) * 2 / d)
    angles = positions.double()[:, None] * theta[None, :]
    z = torch.complex(x[..., :half].double(), x[..., half:].double()) * torch.polar(
        torch.ones_like(angles), angles
    )
    return torch.cat([z.real, z.imag], dim=-1)


def test_cos_sin_tables(kata):
    m = kata("rope")
    cos, sin = m.rope_cos_sin(4, torch.tensor([0, 1, 2]), base=100.0)
    # head_dim 4: theta = [1, 1/10]; positions 0, 1, 2
    angles = torch.tensor([[0.0, 0.0], [1.0, 0.1], [2.0, 0.2]])
    want_cos = torch.cat([angles.cos(), angles.cos()], dim=-1)
    want_sin = torch.cat([angles.sin(), angles.sin()], dim=-1)
    if cos.shape != (3, 4) or sin.shape != (3, 4):
        fail(
            f"rope_cos_sin(4, 3 positions) : attendu deux tables (3, 4), obtenu {tuple(cos.shape)} "
            f"et {tuple(sin.shape)}"
        )
    if cos.dtype != torch.float32 or sin.dtype != torch.float32:
        fail(f"rope_cos_sin : attendu des float32, obtenu {cos.dtype} et {sin.dtype}")
    if max_gap(cos, want_cos) > 1e-6 or max_gap(sin, want_sin) > 1e-6:
        fail(
            "base 100, head_dim 4, position 2 : attendu cos = "
            f"{[round(v, 4) for v in want_cos[2].tolist()]}, "
            f"obtenu {[round(v, 4) for v in cos[2].tolist()]}"
        )


@pytest.mark.parametrize("base", [10000.0, 500000.0])
def test_apply_rope_matches_complex_rotation(kata, base):
    m = kata("rope")
    torch.manual_seed(0)
    x = torch.randn(2, 3, 7, 16)
    positions = torch.arange(5, 12)
    cos, sin = m.rope_cos_sin(16, positions, base=base)
    got = m.apply_rope(x, cos, sin)
    want = complex_rope(x, positions, base)
    if got.shape != x.shape or max_gap(got, want) > 1e-5:
        fail(
            f"base {base:g}, positions 5 à 11 : attendu chaque paire (x[i], x[i + 8]) tournée "
            f"de p·θ_i, obtenu {describe(got, want)}"
        )


def test_position_zero_and_norm(kata):
    m = kata("rope")
    x = torch.randn(1, 2, 6, 8)
    cos, sin = m.rope_cos_sin(8, torch.arange(6))
    y = m.apply_rope(x, cos, sin)
    if max_gap(y[:, :, 0], x[:, :, 0]) > 1e-6:
        fail("position 0 : attendu le vecteur inchangé (angle nul), obtenu un vecteur modifié")
    half = 4
    pair_x = x[..., :half] ** 2 + x[..., half:] ** 2
    pair_y = y[..., :half] ** 2 + y[..., half:] ** 2
    if max_gap(pair_x, pair_y) > 1e-4:
        fail(
            "longueurs : attendu chaque paire (x[i], x[i + d/2]) de même longueur après rotation, "
            "obtenu un écart"
        )


def test_score_depends_on_gap_only(kata):
    m = kata("rope")
    torch.manual_seed(3)
    q, k = torch.randn(32), torch.randn(32)
    cos, sin = m.rope_cos_sin(32, torch.arange(200))

    def score(i, j):
        qi = m.apply_rope(q.view(1, 32).expand(1, 32), cos[i : i + 1], sin[i : i + 1])
        kj = m.apply_rope(k.view(1, 32).expand(1, 32), cos[j : j + 1], sin[j : j + 1])
        return float((qi * kj).sum())

    base = score(2, 9)
    for shift in (10, 57, 150):
        moved = score(2 + shift, 9 + shift)
        if abs(moved - base) > 1e-3:
            fail(
                f"q en position {2 + shift}, k en {9 + shift} : attendu le même score qu'en 2 et 9 "
                f"(écart de 7 dans les deux cas), soit {base:.4f} ; obtenu {moved:.4f}"
            )
    if abs(score(9, 2) - base) < 1e-3:
        fail(
            "q en 9, k en 2 : attendu un autre score qu'en 2 et 9 (l'écart change de signe), "
            "obtenu le même"
        )


def test_offset_positions_match_table_slice(kata):
    m = kata("rope")
    cos_all, sin_all = m.rope_cos_sin(8, torch.arange(20))
    cos5, sin5 = m.rope_cos_sin(8, torch.arange(15, 20))
    if max_gap(cos_all[15:], cos5) > 1e-6 or max_gap(sin_all[15:], sin5) > 1e-6:
        fail(
            "positions 15 à 19 : attendu les lignes 15 à 19 de la table des positions 0 à 19, "
            "obtenu d'autres valeurs"
        )


def test_keeps_dtype(kata):
    m = kata("rope")
    x = torch.randn(1, 1, 4, 8).to(torch.bfloat16)
    cos, sin = m.rope_cos_sin(8, torch.arange(4))
    y = m.apply_rope(x, cos, sin)
    if y.dtype != torch.bfloat16:
        fail(f"entrée bfloat16 : attendu une sortie bfloat16, obtenu {y.dtype}")


def test_matches_transformers_llama(kata):
    transformers = pytest.importorskip("transformers")
    llama = pytest.importorskip("transformers.models.llama.modeling_llama")

    m = kata("rope")
    cfg = transformers.LlamaConfig(hidden_size=64, num_attention_heads=4, rope_theta=500000.0)
    rotary = llama.LlamaRotaryEmbedding(cfg)
    torch.manual_seed(4)
    q, k = torch.randn(1, 4, 9, 16), torch.randn(1, 4, 9, 16)
    position_ids = torch.arange(3, 12)[None]
    cos_ref, sin_ref = rotary(q, position_ids)
    q_ref, k_ref = llama.apply_rotary_pos_emb(q, k, cos_ref, sin_ref)
    cos, sin = m.rope_cos_sin(16, torch.arange(3, 12), base=500000.0)
    if (
        max_gap(m.apply_rope(q, cos, sin), q_ref) > 1e-5
        or max_gap(m.apply_rope(k, cos, sin), k_ref) > 1e-5
    ):
        fail(
            "attendu les requêtes et clés tournées de transformers (Llama, base 500 000), obtenu "
            "un écart"
        )


def test_rejects_bad_args(kata, expect_error):
    m = kata("rope")
    expect_error(
        ValueError,
        lambda: m.rope_cos_sin(7, torch.arange(3)),
        "rope_cos_sin avec head_dim impair (7)",
    )
    expect_error(
        ValueError,
        lambda: m.rope_cos_sin(8, torch.zeros(2, 3)),
        "rope_cos_sin avec des positions 2-D",
    )
    cos, sin = m.rope_cos_sin(8, torch.arange(4))
    expect_error(
        ValueError,
        lambda: m.apply_rope(torch.randn(1, 1, 5, 8), cos, sin),
        "apply_rope avec 5 positions pour une table de 4",
    )
