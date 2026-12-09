"""P17 lab · NanoLLM, a Llama-style decoder built from YOUR katas (provided).

The block of 2026 (P17 §1 to §3): pre-normalization by RMSNorm (P17.2), a SwiGLU MLP (P17.3),
RoPE on the queries and keys (P17.5), grouped-query attention (P17.7), no bias anywhere, the
output layer tied to the token embeddings, and the KV cache contract of P17.8.

    from nanollm import Config, NanoLLM
    model = NanoLLM(Config(dim=256, n_layers=6, n_heads=8, n_kv_heads=2))
    logits = model(ids)                     # ids (B, T) -> logits (B, T, vocab_size)

Attention: ``Config.attention = "sdpa"`` (default) calls ``F.scaled_dot_product_attention``,
which never builds the T x T matrix on CPU and GPU (P17 §4); ``"kata"`` calls YOUR
``grouped_query_attention``, written by hand. Both give the same logits (``check_llama.py``).

Your katas are imported from ``../katas`` (the layout of ``mon_travail/P17_…/``) or from this
folder (on Kaggle, put them next to this file).
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "katas"))

from attention import grouped_query_attention  # noqa: E402  (P17.7)
from layers import RMSNorm, SwiGLU, swiglu_hidden_dim  # noqa: E402  (P17.2, P17.3)
from rope import apply_rope, rope_cos_sin  # noqa: E402  (P17.5)


@dataclass
class Config:
    vocab_size: int = 4096
    dim: int = 256
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 2
    hidden_dim: int | None = None  # None: swiglu_hidden_dim(dim, multiple_of=32)
    max_seq_len: int = 256
    rope_base: float = 10000.0
    norm_eps: float = 1e-5
    attention: str = "sdpa"  # "sdpa" or "kata"

    def __post_init__(self) -> None:
        if self.dim % self.n_heads or self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must divide dim, and n_kv_heads must divide n_heads")
        if self.hidden_dim is None:
            self.hidden_dim = swiglu_hidden_dim(self.dim, multiple_of=32)
        if self.attention not in ("sdpa", "kata"):
            raise ValueError(f"attention must be 'sdpa' or 'kata', got {self.attention!r}")

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads


class Attention(nn.Module):
    def __init__(self, cfg: Config, layer_id: int) -> None:
        super().__init__()
        self.cfg, self.layer_id = cfg, layer_id
        hd = cfg.head_dim
        self.wq = nn.Linear(cfg.dim, cfg.n_heads * hd, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * hd, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * hd, bias=False)
        self.wo = nn.Linear(cfg.n_heads * hd, cfg.dim, bias=False)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, cache=None
    ) -> torch.Tensor:
        b, t, _ = x.shape
        hd, cfg = self.cfg.head_dim, self.cfg
        q = self.wq(x).view(b, t, cfg.n_heads, hd).transpose(1, 2)  # (B, H, T, hd)
        k = self.wk(x).view(b, t, cfg.n_kv_heads, hd).transpose(1, 2)  # (B, Hkv, T, hd)
        v = self.wv(x).view(b, t, cfg.n_kv_heads, hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)  # positions: in cos and sin
        if cache is not None:
            k, v = cache.update(self.layer_id, k, v)  # (B, Hkv, T_cached + T, hd)
        if cfg.attention == "kata":
            out = grouped_query_attention(q, k, v, causal=True)
        elif k.shape[2] == t:  # no cached keys: the usual causal mask
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:  # new queries after cached keys: they see every key up to their own position
            allowed = torch.ones(t, k.shape[2], dtype=torch.bool, device=x.device).tril(
                k.shape[2] - t
            )
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, enable_gqa=True)
        return self.wo(out.transpose(1, 2).reshape(b, t, cfg.n_heads * hd))


class Block(nn.Module):
    """Pre-norm block: x + attention(norm(x)), then h + mlp(norm(h))."""

    def __init__(self, cfg: Config, layer_id: int) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.attention = Attention(cfg, layer_id)
        self.ffn_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.feed_forward = SwiGLU(cfg.dim, cfg.hidden_dim)

    def forward(self, x, cos, sin, cache=None):
        h = x + self.attention(self.attention_norm(x), cos, sin, cache)
        return h + self.feed_forward(self.ffn_norm(h))


class NanoLLM(nn.Module):
    def __init__(self, cfg: Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_layers = cfg.n_layers
        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.output = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.output.weight = self.tok_embeddings.weight  # tied (workbookIA B2)
        self.apply(self._init_weights)
        for (
            name,
            p,
        ) in self.named_parameters():  # the two projections that write in the residual stream
            if name.endswith(("attention.wo.weight", "feed_forward.w2.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear | nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, ids: torch.Tensor, cache=None) -> torch.Tensor:
        """ids (B, T) -> logits (B, T, vocab_size); with a cache, ``ids`` are the new tokens."""
        start = 0 if cache is None else cache.seq_len
        t = ids.shape[1]
        if start + t > self.cfg.max_seq_len:
            raise ValueError(f"{start + t} positions exceed max_seq_len = {self.cfg.max_seq_len}")
        cos, sin = rope_cos_sin(
            self.cfg.head_dim, torch.arange(start, start + t), self.cfg.rope_base
        )
        cos, sin = cos.to(ids.device), sin.to(ids.device)
        x = self.tok_embeddings(ids)
        for layer in self.layers:
            x = layer(x, cos, sin, cache)
        return self.output(self.norm(x))

    def num_params(self, non_embedding: bool = True) -> int:
        """Number of parameters; ``non_embedding`` leaves out the (tied) embedding table.

        Kaplan et al. (2020) count the parameters this way for their scaling laws.
        """
        n = sum(p.numel() for p in self.parameters())
        return n - self.tok_embeddings.weight.numel() if non_embedding else n

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.json").write_text(json.dumps(asdict(self.cfg), indent=2) + "\n")
        torch.save(self.state_dict(), folder / "model.pt")

    @classmethod
    def load(cls, folder: Path, **overrides) -> NanoLLM:
        cfg = Config(**{**json.loads((folder / "config.json").read_text()), **overrides})
        model = cls(cfg)
        model.load_state_dict(
            torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
        )
        return model
