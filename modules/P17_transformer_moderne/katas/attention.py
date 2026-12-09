"""P17 · Grouped-query attention, written by hand (P17.7).

In multi-head attention (MHA), every query head has its own key and value head. Grouped-query
attention (GQA, J. Ainslie et al., 2023) shares each key/value head between a GROUP of query
heads; with a single key/value head for all, it is multi-query attention (MQA, N. Shazeer,
2019). The KV cache shrinks by the factor Hq / Hkv (workbookIA B3, §203.4 and §203.9).

Run the tests (a few seconds):
    python -m pytest modules/P17_transformer_moderne/tests/test_attention.py -q
"""

import math  # noqa: F401 (you will need it)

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
    raise NotImplementedError("P17.7")
