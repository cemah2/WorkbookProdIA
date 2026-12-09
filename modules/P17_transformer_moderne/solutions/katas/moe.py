"""P17 · A top-k mixture-of-experts router and its load-balancing loss (P17.12).

A sparse mixture of experts (MoE) replaces the MLP of a block by E MLPs, the "experts", and a
router: a linear layer that gives every token one score per expert. Each token goes through
its k best experts only, and their outputs are mixed with the router's weights. Without care,
the router sends most tokens to a few experts; the auxiliary loss of the Switch Transformer
(W. Fedus, B. Zoph and N. Shazeer, 2021), used for top-k by Mixtral (A. Jiang et al., 2024),
pushes it toward a balanced load.

Run the tests (a few seconds):
    python -m pytest modules/P17_transformer_moderne/tests/test_moe.py -q
"""

import torch
from torch import nn


def route_top_k(router_logits: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose the k experts of every token, and their weights (the routing of Mixtral).

    Args:
        router_logits: shape ``(N, E)``, one score per token and per expert.
        k: number of experts per token, 1 <= k <= E.

    Computation: ``probs = softmax(router_logits, dim=-1)`` in float32; the k largest
    probabilities of each token, in DECREASING order (``torch.topk``), and their indices; the
    weights are these k probabilities divided by their sum (they sum to 1).

    Returns:
        ``(weights, indices)``: float32 ``(N, k)`` and int64 ``(N, k)``.

    Raises:
        ValueError: if ``router_logits`` is not 2-D, or k is outside ``1 … E``.
    """
    if router_logits.dim() != 2:
        raise ValueError(
            f"router_logits must be (tokens, experts), got {tuple(router_logits.shape)}"
        )
    n_experts = router_logits.shape[1]
    if not 1 <= k <= n_experts:
        raise ValueError(f"k must be in 1 … {n_experts}, got {k}")
    probs = torch.softmax(router_logits.float(), dim=-1)
    top_probs, indices = torch.topk(probs, k, dim=-1)
    return top_probs / top_probs.sum(dim=-1, keepdim=True), indices


def load_balancing_loss(
    router_logits: torch.Tensor, indices: torch.Tensor, n_experts: int
) -> torch.Tensor:
    """Auxiliary load-balancing loss (Switch Transformer, extended to top-k as in Mixtral).

    Args:
        router_logits: ``(N, E)``, the scores the routing was computed from.
        indices: ``(N, k)``, the chosen experts (from ``route_top_k``).
        n_experts: E.

    With ``P_e`` the mean over the N tokens of ``softmax(router_logits)[:, e]`` (float32) and
    ``f_e`` the number of (token, slot) choices of expert e divided by N (so the ``f_e`` sum
    to k)::

        loss = n_experts * sum over e of f_e * P_e

    The counts ``f`` carry no gradient; ``P`` does: the loss lowers the probability of the
    experts that receive many tokens. It equals k when both the probabilities and the choices
    are uniform (``f_e = k / E``, ``P_e = 1 / E``), and grows when the most chosen experts are
    also those the router favours (the collapse it fights).

    Returns:
        A float32 scalar tensor.

    Raises:
        ValueError: if the shapes disagree (N, E) or an index is outside ``0 … E-1``.
    """
    if router_logits.dim() != 2 or router_logits.shape[1] != n_experts:
        raise ValueError(
            f"router_logits must be (tokens, {n_experts}), got {tuple(router_logits.shape)}"
        )
    if indices.dim() != 2 or indices.shape[0] != router_logits.shape[0]:
        raise ValueError(
            f"indices must be ({router_logits.shape[0]}, k), got {tuple(indices.shape)}"
        )
    if indices.numel() and (indices.min() < 0 or indices.max() >= n_experts):
        raise ValueError(f"expert indices must be in 0 … {n_experts - 1}")
    n_tokens = router_logits.shape[0]
    probs = torch.softmax(router_logits.float(), dim=-1)
    p = probs.mean(dim=0)  # (E,): mean router probability of every expert
    counts = torch.bincount(indices.reshape(-1), minlength=n_experts).float()
    f = counts / n_tokens  # (E,): share of the tokens' choices; no gradient
    return n_experts * (f * p).sum()


def moe_forward(
    x: torch.Tensor, router: nn.Module, experts: nn.ModuleList, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """A sparse MoE layer: every token through its k experts, mixed by the router's weights.

    Args:
        x: tokens, shape ``(N, d)`` (flatten batch and time before calling).
        router: maps ``(N, d)`` to the logits ``(N, E)`` (an ``nn.Linear(d, E, bias=False)``).
        experts: E modules, each mapping ``(n, d)`` to ``(n, d)`` (SwiGLU MLPs in practice).
        k: experts per token.

    For every token n, with ``weights, indices = route_top_k(router(x), k)``::

        y[n] = sum over j of weights[n, j] * experts[indices[n, j]](x[n])

    Each expert is called AT MOST ONCE, on the batch of the tokens routed to it (in any of
    their k slots), and not at all when no token chose it; the weights are cast to ``x``'s
    dtype before mixing.

    Returns:
        ``(y, router_logits)``: ``y`` of the shape and dtype of ``x``; the logits ``(N, E)``,
        kept for the load-balancing loss.
    """
    router_logits = router(x)
    weights, indices = route_top_k(router_logits, k)
    weights = weights.to(x.dtype)
    y = torch.zeros_like(x)
    for e, expert in enumerate(experts):
        token_idx, slot = torch.nonzero(indices == e, as_tuple=True)  # who chose e, in which slot
        if token_idx.numel() == 0:
            continue
        out = expert(x[token_idx])  # one call, on its tokens only
        y.index_add_(0, token_idx, out * weights[token_idx, slot, None])
    return y, router_logits
