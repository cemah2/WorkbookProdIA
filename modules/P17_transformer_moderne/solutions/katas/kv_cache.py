"""P17 · Generating with a KV cache, identical to recomputing everything (P17.8).

With a causal mask, adding a token at the end changes none of the earlier positions: in every
layer, the keys and values of the tokens already seen are the same as at the previous step.
The KV cache keeps them, so that each new token goes through the model ALONE (workbookIA B3,
§203.9).

The model contract (the lab's ``NanoLLM`` and the tests' small model follow it):

* ``model(ids, cache=None)`` returns the logits ``(B, T, V)`` of the T tokens ``ids``
  ``(B, T)``;
* without a cache, ``ids`` is the whole sequence, at positions 0 … T-1;
* with a cache, ``ids`` are the NEW tokens only: the model reads ``cache.seq_len`` (the number
  of positions already cached) to give them positions ``seq_len … seq_len + T - 1``, then, in
  every layer ``i``, calls ``k_all, v_all = cache.update(i, k, v)`` and attends to the whole
  of ``k_all`` and ``v_all``;
* ``model.n_layers`` is its number of layers.

Run the tests (a few seconds):
    python -m pytest modules/P17_transformer_moderne/tests/test_kv_cache.py -q
"""

import torch


class KVCache:
    """The keys and values of every layer, for every position already processed.

    ``KVCache(n_layers)`` starts empty.

    * ``update(layer, k, v)``: ``k`` and ``v`` have shape ``(B, Hkv, T_new, D)``. They are
      appended along the time axis (``dim=2``) to what layer ``layer`` already holds (or
      become its content, the first time), and the FULL cached tensors
      ``(B, Hkv, T_old + T_new, D)`` are returned as ``(k_all, v_all)``.
    * ``seq_len``: a property, the number of positions held by layer 0 (0 while empty). The
      model reads it BEFORE updating any layer, to know the position of its first new token.

    Raises:
        ValueError: ``n_layers`` < 1; in ``update``, a layer index outside ``0 … n_layers-1``,
            or ``k`` and ``v`` of different shapes.
    """

    def __init__(self, n_layers: int) -> None:
        if n_layers < 1:
            raise ValueError(f"n_layers must be at least 1, got {n_layers}")
        self.keys: list[torch.Tensor | None] = [None] * n_layers
        self.values: list[torch.Tensor | None] = [None] * n_layers

    @property
    def seq_len(self) -> int:
        return 0 if self.keys[0] is None else self.keys[0].shape[2]

    def update(
        self, layer: int, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= layer < len(self.keys):
            raise ValueError(f"layer must be in 0 … {len(self.keys) - 1}, got {layer}")
        if k.shape != v.shape:
            raise ValueError(
                f"k and v must have the same shape, got {tuple(k.shape)} and {tuple(v.shape)}"
            )
        if self.keys[layer] is None:
            self.keys[layer], self.values[layer] = k, v
        else:
            self.keys[layer] = torch.cat([self.keys[layer], k], dim=2)
            self.values[layer] = torch.cat([self.values[layer], v], dim=2)
        return self.keys[layer], self.values[layer]


def next_token(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Provided: choose the next token from the logits ``(B, V)`` of the last position.

    ``temperature == 0``: the most probable token (``argmax``, greedy). Otherwise, the logits
    are divided by the temperature, all but the ``top_k`` largest are set to -inf (when
    ``top_k`` is given), and one token is drawn with ``torch.multinomial`` from the softmax.
    Returns the ids, shape ``(B, 1)``.
    """
    if temperature == 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None:
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.no_grad()
def generate(
    model,
    prompt: torch.Tensor,
    max_new_tokens: int,
    *,
    use_cache: bool = True,
    temperature: float = 0.0,
    top_k: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Generate ``max_new_tokens`` tokens after ``prompt``, with or without a KV cache.

    Args:
        model: follows the contract of this file's docstring.
        prompt: ids, shape ``(B, T0)``, T0 >= 1.
        max_new_tokens: number of tokens to add (0 returns the prompt).
        use_cache: True: ONE call on the whole prompt with a new ``KVCache(model.n_layers)``
            (the "prefill"), whose last logits give the first new token; then one call per
            new token with that token only, ``(B, 1)``, except after the last one (its logits
            would not be used): ``max_new_tokens`` new tokens cost ``max_new_tokens`` calls.
            False: one call per new token on the WHOLE sequence so far, without a cache.
        temperature, top_k, generator: passed to ``next_token`` (provided), applied to the
            logits of the LAST position after each call.

    Both modes give the same tokens (the same draws too, with the same generator seed).

    Returns:
        The prompt followed by the new tokens, shape ``(B, T0 + max_new_tokens)``.

    Raises:
        ValueError: if ``prompt`` is not 2-D with at least one token, or ``max_new_tokens`` < 0.
    """
    if prompt.dim() != 2 or prompt.shape[1] < 1:
        raise ValueError(
            f"prompt must be (batch, time) with at least one token, got {tuple(prompt.shape)}"
        )
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
    ids = prompt
    if max_new_tokens == 0:
        return ids
    if use_cache:
        cache = KVCache(model.n_layers)
        logits = model(ids, cache=cache)  # prefill: the whole prompt at once
        for step in range(max_new_tokens):
            new = next_token(logits[:, -1], temperature, top_k, generator)
            ids = torch.cat([ids, new], dim=1)
            if step < max_new_tokens - 1:
                logits = model(new, cache=cache)  # only the new token goes through
    else:
        for _ in range(max_new_tokens):
            logits = model(ids)  # the whole sequence, every time
            new = next_token(logits[:, -1], temperature, top_k, generator)
            ids = torch.cat([ids, new], dim=1)
    return ids
