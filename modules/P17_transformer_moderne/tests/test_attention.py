"""Tests of P17.7 (grouped-query attention), katas/attention.py.

Oracle: ``torch.nn.functional.scaled_dot_product_attention`` (PyTorch 2.11), on key/value
heads repeated with ``repeat_interleave``, with ``enable_gqa=True``, and with an explicit
boolean mask for the causal case with fewer queries than keys (SDPA's ``is_causal`` aligns
that case top-left, the cache needs bottom-right). The kata must not call SDPA itself."""

import pytest
import torch
import torch.nn.functional as F


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def max_gap(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().double() - b.detach().double()).abs().max())


def describe(got: torch.Tensor, want: torch.Tensor) -> str:
    if got.shape != want.shape:
        return f"la forme {tuple(got.shape)}"
    return f"un écart de {max_gap(got, want):.2e}"


def reference(q, k, v, causal):
    group = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(group, dim=1), v.repeat_interleave(group, dim=1)
    if not causal:
        return F.scaled_dot_product_attention(q, k, v)
    tq, tk = q.shape[2], k.shape[2]
    allowed = torch.ones(tq, tk, dtype=torch.bool).tril(diagonal=tk - tq)  # bottom-right
    return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)


@pytest.fixture
def no_sdpa(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("F.scaled_dot_product_attention est interdit dans ce kata")

    monkeypatch.setattr(F, "scaled_dot_product_attention", refuse)
    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", refuse)


def run(kata, q, k, v, causal):
    f = kata("attention").grouped_query_attention
    return f(q, k, v, causal=causal)


@pytest.mark.parametrize(
    "hq, hkv, label", [(4, 4, "MHA"), (8, 2, "GQA, groupes de 4"), (6, 1, "MQA")]
)
@pytest.mark.parametrize("causal", [True, False])
def test_matches_sdpa(kata, hq, hkv, label, causal):
    torch.manual_seed(0)
    q = torch.randn(2, hq, 7, 16, dtype=torch.float64)
    k = torch.randn(2, hkv, 7, 16, dtype=torch.float64)
    v = torch.randn(2, hkv, 7, 16, dtype=torch.float64)
    want = reference(q, k, v, causal)
    got = run(kata, q, k, v, causal)
    if got.shape != want.shape or max_gap(got, want) > 1e-10:
        fail(
            f"{label} ({hq} têtes de requêtes, {hkv} de clés), causal={causal} : attendu la "
            f"sortie de F.scaled_dot_product_attention (en float64, à 1e-10 près), obtenu "
            f"{describe(got, want)}"
        )


def test_group_order_is_repeat_interleave(kata):
    q = torch.randn(1, 4, 3, 8, dtype=torch.float64)
    k = torch.randn(1, 2, 3, 8, dtype=torch.float64)
    v = (
        torch.stack([torch.zeros(3, 8), torch.ones(3, 8)]).unsqueeze(0).double()
    )  # head 0 → 0, head 1 → 1
    got = run(kata, q, k, v, False)
    means = [round(float(got[0, h].mean()), 3) for h in range(4)]
    if means != [0.0, 0.0, 1.0, 1.0]:
        fail(
            "4 têtes de requêtes, 2 de clés et valeurs (la valeur 0 partout pour la tête 0, 1 pour "
            "la "
            "tête 1) : attendu les têtes de requêtes 0 et 1 sur la tête 0, 2 et 3 sur la tête 1, "
            "soit "
            f"[0, 0, 1, 1] ; obtenu {means}"
        )


def test_decoding_one_query_many_keys(kata):
    torch.manual_seed(1)
    q = torch.randn(1, 8, 1, 16, dtype=torch.float64)
    k = torch.randn(1, 2, 10, 16, dtype=torch.float64)
    v = torch.randn(1, 2, 10, 16, dtype=torch.float64)
    want = reference(q, k, v, True)  # the last position sees all ten keys
    got = run(kata, q, k, v, True)
    if max_gap(got, want) > 1e-10:
        fail(
            "1 requête (le dernier token) face à 10 clés, causal : attendu qu'elle voie les 10 "
            "clés, obtenu un autre résultat"
        )


def test_causal_fewer_queries_bottom_right(kata):
    torch.manual_seed(2)
    q = torch.randn(1, 2, 3, 8, dtype=torch.float64)
    k = torch.randn(1, 2, 7, 8, dtype=torch.float64)
    v = torch.randn(1, 2, 7, 8, dtype=torch.float64)
    want = reference(q, k, v, True)
    got = run(kata, q, k, v, True)
    if max_gap(got, want) > 1e-10:
        fail(
            "3 requêtes face à 7 clés, causal : attendu que les requêtes soient les positions 4, "
            "5, 6 "
            "(la requête 0 voit les clés 0 à 4), obtenu un autre masque"
        )


def test_future_does_not_change_past(kata):
    torch.manual_seed(3)
    q = torch.randn(1, 4, 6, 8, dtype=torch.float64)
    k = torch.randn(1, 2, 6, 8, dtype=torch.float64)
    v = torch.randn(1, 2, 6, 8, dtype=torch.float64)
    out = run(kata, q, k, v, True)
    k2, v2 = k.clone(), v.clone()
    k2[:, :, 5] += 10.0
    v2[:, :, 5] -= 10.0
    out2 = run(kata, q, k2, v2, True)
    if max_gap(out[:, :, :5], out2[:, :, :5]) > 1e-12:
        fail(
            "causal : attendu que changer la clé et la valeur de la position 5 ne change aucune "
            "sortie des positions 0 à 4, obtenu un changement"
        )


def test_does_not_call_sdpa(kata, no_sdpa):
    q = torch.randn(1, 2, 3, 4)
    k = torch.randn(1, 1, 3, 4)
    try:
        run(kata, q, k, k.clone(), True)
    except AssertionError as error:
        fail(f"attendu une attention écrite à la main, obtenu : {error}")


def test_float32_keeps_dtype(kata):
    q = torch.randn(1, 4, 5, 8)
    k = torch.randn(1, 2, 5, 8)
    got = run(kata, q, k, k.clone(), True)
    if got.dtype != torch.float32:
        fail(f"entrées float32 : attendu une sortie float32, obtenu {got.dtype}")


@pytest.mark.parametrize(
    "bad",
    [
        ("3 têtes de clés pour 8 de requêtes", (1, 8, 4, 8), (1, 3, 4, 8), (1, 3, 4, 8), True),
        ("k et v de formes différentes", (1, 4, 4, 8), (1, 2, 4, 8), (1, 2, 5, 8), True),
        ("tailles de tête différentes", (1, 4, 4, 8), (1, 2, 4, 6), (1, 2, 4, 6), True),
        ("5 requêtes pour 3 clés, causal", (1, 2, 5, 8), (1, 2, 3, 8), (1, 2, 3, 8), True),
        ("q en 3-D", (4, 4, 8), (1, 2, 4, 8), (1, 2, 4, 8), False),
    ],
    ids=lambda bad: bad[0],
)
def test_rejects_bad_shapes(kata, expect_error, bad):
    name, qs, ks, vs, causal = bad
    f = kata("attention").grouped_query_attention
    expect_error(
        ValueError,
        lambda: f(torch.randn(*qs), torch.randn(*ks), torch.randn(*vs), causal=causal),
        f"grouped_query_attention avec {name}",
    )
