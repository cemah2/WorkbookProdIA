"""P17 · Grouped-query attention, written by hand (P17.7).

In multi-head attention (MHA), every query head has its own key and value head. Grouped-query
attention (GQA, J. Ainslie et al., 2023) shares each key/value head between a GROUP of query
heads; with a single key/value head for all, it is multi-query attention (MQA, N. Shazeer,
2019). The KV cache shrinks by the factor Hq / Hkv (workbookIA B3, §203.4 and §203.9).

Run the tests (a few seconds):
    python -m pytest modules/P17_transformer_moderne/tests/test_attention.py -q
"""

import math

import torch


def grouped_query_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, causal: bool = True
) -> torch.Tensor:
    """Scaled dot-product attention with grouped key/value heads, without
    ``F.scaled_dot_product_attention``.

    Args:
        q: queries, shape ``(B, Hq, Tq, D)``.
        k, v: keys and values, shape ``(B, Hkv, Tk, D)``, where ``Hkv`` divides ``Hq``.
            Query head ``h`` uses key/value head ``h // (Hq // Hkv)``: with Hq = 8 and
            Hkv = 2, query heads 0 to 3 use head 0, heads 4 to 7 use head 1 (the order of
            ``repeat_interleave``, not of ``repeat``).
        causal: if True, the Tq queries are the LAST Tq positions of the Tk keys (as when
            generating with a KV cache: Tq new tokens after Tk - Tq cached ones), and query
            ``i`` may look at keys ``j <= i + (Tk - Tq)`` only. With Tq == Tk, it is the usual
            causal mask.

    Computation, in the dtype of ``q``: scores = q @ kᵀ / sqrt(D) of shape (B, Hq, Tq, Tk);
    masked scores set to -inf; softmax over the last axis; weights @ v.

    Returns:
        The attention output, shape ``(B, Hq, Tq, D)``.

    Raises:
        ValueError: if the tensors are not 4-D, if batch sizes, head sizes or key/value
            shapes disagree, if Hkv does not divide Hq, or if causal and Tq > Tk.
    """
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("q, k and v must be 4-D: (batch, heads, time, head_dim)")
    b, hq, tq, d = q.shape
    if k.shape != v.shape or k.shape[0] != b or k.shape[3] != d:
        raise ValueError(
            f"incompatible shapes: q {tuple(q.shape)}, k {tuple(k.shape)}, v {tuple(v.shape)}"
        )
    hkv, tk = k.shape[1], k.shape[2]
    if hq % hkv:
        raise ValueError(f"the {hkv} key/value heads must divide the {hq} query heads")
    if causal and tq > tk:
        raise ValueError(f"causal attention needs Tq <= Tk, got {tq} queries for {tk} keys")
    group = hq // hkv
    k = k.repeat_interleave(group, dim=1)  # (B, Hq, Tk, D): head h gets key head h // group
    v = v.repeat_interleave(group, dim=1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)  # (B, Hq, Tq, Tk)
    if causal:
        offset = tk - tq  # the queries are the last Tq positions
        rows = torch.arange(tq, device=q.device)[:, None]
        cols = torch.arange(tk, device=q.device)[None, :]
        scores = scores.masked_fill(cols > rows + offset, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    return weights @ v
