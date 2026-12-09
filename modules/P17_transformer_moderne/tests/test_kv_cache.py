"""Tests of P17.8 (KV cache and generation), katas/kv_cache.py.

Oracle: generation WITHOUT a cache, which recomputes the whole sequence at every step, on a
small causal language model written here (float64, learned positions, two layers) that follows
the contract of the kata's docstring; a spy records what the model receives."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


class TinyCausalLM(nn.Module):
    """Two attention layers, learned positions, follows the contract of katas/kv_cache.py."""

    def __init__(self, vocab=11, dim=16, heads=2, layers=2, max_len=64):
        super().__init__()
        torch.manual_seed(0)
        self.n_layers, self.heads = layers, heads
        self.emb = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(max_len, dim)
        self.qkv = nn.ModuleList(nn.Linear(dim, 3 * dim) for _ in range(layers))
        self.out = nn.ModuleList(nn.Linear(dim, dim) for _ in range(layers))
        self.head = nn.Linear(dim, vocab)
        self.double()
        self.calls: list[tuple[int, int]] = []  # (T of ids, cache length before the call)

    def forward(self, ids, cache=None):
        start = 0 if cache is None else cache.seq_len
        self.calls.append((ids.shape[1], start))
        b, t = ids.shape
        x = self.emb(ids) + self.pos(torch.arange(start, start + t))
        for i in range(self.n_layers):
            q, k, v = self.qkv[i](x).view(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
            if cache is not None:
                k, v = cache.update(i, k, v)
            tk = k.shape[2]
            allowed = torch.ones(t, tk, dtype=torch.bool).tril(diagonal=tk - t)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
            x = x + self.out[i](a.transpose(1, 2).reshape(b, t, -1))
        return self.head(x)


@pytest.fixture
def model():
    return TinyCausalLM().eval()


def test_cache_update_and_seq_len(kata):
    m = kata("kv_cache")
    cache = m.KVCache(3)
    if cache.seq_len != 0:
        fail(f"cache vide : attendu seq_len = 0, obtenu {cache.seq_len}")
    k1, v1 = torch.randn(2, 4, 5, 8), torch.randn(2, 4, 5, 8)
    k_all, v_all = cache.update(0, k1, v1)
    if tuple(k_all.shape) != (2, 4, 5, 8) or not torch.equal(k_all, k1):
        fail(
            "premier update de la couche 0 : attendu k tel quel (2, 4, 5, 8), obtenu "
            f"{tuple(k_all.shape)}"
        )
    k2, v2 = torch.randn(2, 4, 1, 8), torch.randn(2, 4, 1, 8)
    k_all, v_all = cache.update(0, k2, v2)
    if (
        tuple(k_all.shape) != (2, 4, 6, 8)
        or not torch.equal(k_all[:, :, 5:], k2)
        or not torch.equal(v_all[:, :, :5], v1)
    ):
        fail(
            "second update : attendu les clés ajoutées sur l'axe du temps (dim 2), forme (2, 4, "
            f"6, 8) ; obtenu {tuple(k_all.shape)}"
        )
    if cache.seq_len != 6:
        fail(
            "après 5 puis 1 positions dans la couche 0 : attendu seq_len = 6, obtenu "
            f"{cache.seq_len}"
        )
    k_other, _ = cache.update(2, k2, v2)
    if tuple(k_other.shape) != (2, 4, 1, 8):
        fail(f"couche 2 : attendu son propre cache (1 position), obtenu {tuple(k_other.shape)}")


def test_cache_rejects_bad_args(kata, expect_error):
    m = kata("kv_cache")
    expect_error(ValueError, lambda: m.KVCache(0), "KVCache(0)")
    cache = m.KVCache(2)
    k = torch.randn(1, 1, 2, 4)
    expect_error(
        ValueError, lambda: cache.update(2, k, k), "update de la couche 2 d'un cache à 2 couches"
    )
    expect_error(
        ValueError,
        lambda: cache.update(0, k, torch.randn(1, 1, 3, 4)),
        "update avec k et v de formes différentes",
    )


@pytest.mark.parametrize("batch, prompt_len, n_new", [(1, 1, 12), (2, 5, 20)])
def test_greedy_cache_equals_recompute(kata, model, batch, prompt_len, n_new):
    m = kata("kv_cache")
    prompt = torch.randint(0, 11, (batch, prompt_len), generator=torch.Generator().manual_seed(1))
    with_cache = m.generate(model, prompt, n_new, use_cache=True)
    without = m.generate(model, prompt, n_new, use_cache=False)
    if tuple(with_cache.shape) != (batch, prompt_len + n_new):
        fail(f"forme : attendu ({batch}, {prompt_len + n_new}), obtenu {tuple(with_cache.shape)}")
    if not torch.equal(with_cache[:, :prompt_len], prompt):
        fail("attendu le prompt au début de la séquence rendue, obtenu autre chose")
    if not torch.equal(with_cache, without):
        first = int((with_cache != without).any(dim=0).nonzero()[0])
        fail(
            f"attendu les mêmes tokens avec et sans cache ; ils diffèrent dès la position {first} "
            "(le nouveau token a-t-il la bonne position ? le cache garde-t-il toutes les couches ?)"
        )


def test_calls_with_and_without_cache(kata, model):
    m = kata("kv_cache")
    prompt = torch.tensor([[1, 2, 3, 4]])
    model.calls.clear()
    m.generate(model, prompt, 5, use_cache=True)
    want = [(4, 0), (1, 4), (1, 5), (1, 6), (1, 7)]
    if model.calls != want:
        fail(
            "avec cache, 4 tokens de prompt et 5 nouveaux : attendu les appels (tokens passés, "
            "seq_len du "
            f"cache) {want} (le prompt une fois, puis un token par pas, sans appel inutile à la "
            f"fin) ; obtenu {model.calls}"
        )
    model.calls.clear()
    m.generate(model, prompt, 3, use_cache=False)
    want = [(4, 0), (5, 0), (6, 0)]
    if model.calls != want:
        fail(f"sans cache : attendu des appels sur toute la séquence {want}, obtenu {model.calls}")


def test_sampling_same_draws(kata, model):
    m = kata("kv_cache")
    prompt = torch.tensor([[3, 1, 4]])
    a = m.generate(
        model,
        prompt,
        15,
        use_cache=True,
        temperature=1.0,
        top_k=5,
        generator=torch.Generator().manual_seed(7),
    )
    b = m.generate(
        model,
        prompt,
        15,
        use_cache=False,
        temperature=1.0,
        top_k=5,
        generator=torch.Generator().manual_seed(7),
    )
    if not torch.equal(a, b):
        fail(
            "tirage (température 1, top-k 5), même graine : attendu les mêmes tokens avec et sans "
            "cache, obtenu deux suites différentes"
        )
    c = m.generate(
        model,
        prompt,
        15,
        use_cache=True,
        temperature=1.0,
        top_k=5,
        generator=torch.Generator().manual_seed(8),
    )
    if torch.equal(a, c):
        fail(
            "tirage avec deux graines différentes : attendu des suites différentes (le générateur "
            "est-il transmis ?), obtenu la même"
        )


def test_zero_new_tokens_and_errors(kata, model, expect_error):
    m = kata("kv_cache")
    prompt = torch.tensor([[1, 2]])
    got = m.generate(model, prompt, 0)
    if not torch.equal(got, prompt):
        fail(f"max_new_tokens = 0 : attendu le prompt tel quel, obtenu {got.tolist()}")
    expect_error(
        ValueError,
        lambda: m.generate(model, torch.tensor([1, 2]), 3),
        "generate avec un prompt 1-D",
    )
    expect_error(
        ValueError,
        lambda: m.generate(model, torch.zeros(1, 0, dtype=torch.long), 3),
        "generate avec un prompt vide",
    )
    expect_error(
        ValueError, lambda: m.generate(model, prompt, -1), "generate avec max_new_tokens = -1"
    )
