"""P17 lab · What the KV cache saves: generation with and without it, timed (P17.9, provided).

    python bench_cache.py runs/nano          # 16-token prompt, 32 / 64 / 128 / 240 new tokens
    python bench_cache.py runs/nano --new 32 240

For each length, YOUR ``generate`` (P17.8) produces the same greedy tokens twice: with the cache
(the prompt once, then one token per call) and without (the whole sequence at every call). The
script checks that both give the same tokens, and prints the time, the tokens per second and
the speed-up, the median of ``--repeat`` runs. It also prints the size of the cache at the end,
2 x layers x kv heads x head size x tokens x 4 bytes (float32), and what it would be without GQA.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch
from nanollm import HERE, NanoLLM

sys.path.insert(0, str(HERE.parent / "katas"))
from kv_cache import KVCache, generate  # noqa: E402  (P17.8)


class MeasuredCache(KVCache):
    """Your cache, which also counts the numbers it holds (keys and values) in every layer."""

    def __init__(self, n_layers: int) -> None:
        super().__init__(n_layers)
        self.numbers: dict[int, int] = {}

    def update(self, layer, k, v):
        k_all, v_all = super().update(layer, k, v)
        self.numbers[layer] = k_all.numel() + v_all.numel()
        return k_all, v_all


def timed(model, prompt, n_new, use_cache, repeat):
    times, out = [], None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = generate(model, prompt, n_new, use_cache=use_cache)
        times.append(time.perf_counter() - t0)
    return statistics.median(times), out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="folder written by train.py")
    parser.add_argument("--prompt-len", type=int, default=16)
    parser.add_argument("--new", type=int, nargs="+", default=[32, 64, 128, 240])
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    model = NanoLLM.load(args.run).eval()
    cfg = model.cfg
    prompt = torch.randint(
        1, cfg.vocab_size, (1, args.prompt_len), generator=torch.Generator().manual_seed(0)
    )
    print(
        f"model: {model.num_params(non_embedding=False):,} parameters, {cfg.n_layers} layers, "
        f"{cfg.n_heads} query heads, {cfg.n_kv_heads} kv heads; prompt {args.prompt_len} tokens; "
        f"{torch.get_num_threads()} threads; median of {args.repeat}"
    )
    print(
        f"{'new':>5} {'no cache (s)':>13} {'cache (s)':>10} {'tok/s no cache':>15} "
        f"{'tok/s cache':>12} {'speed-up':>9}  same tokens"
    )
    for n_new in args.new:
        t_without, a = timed(model, prompt, n_new, False, args.repeat)
        t_with, b = timed(model, prompt, n_new, True, args.repeat)
        print(
            f"{n_new:5d} {t_without:13.3f} {t_with:10.3f} {n_new / t_without:15.1f} "
            f"{n_new / t_with:12.1f} "
            f"{t_without / t_with:8.1f}x  {torch.equal(a, b)}"
        )
    cache = MeasuredCache(cfg.n_layers)
    with torch.no_grad():
        model(torch.randint(1, cfg.vocab_size, (1, cfg.max_seq_len)), cache=cache)
    stored = sum(cache.numbers.values()) * 4
    mha = stored * cfg.n_heads // cfg.n_kv_heads
    print(
        f"cache for {cfg.max_seq_len} tokens: {stored:,} bytes = 2 x {cfg.n_layers} layers x "
        f"{cfg.n_kv_heads} kv heads "
        f"x {cfg.head_dim} x {cfg.max_seq_len} tokens x 4 bytes; with {cfg.n_heads} kv heads "
        f"(MHA): {mha:,} bytes"
    )


if __name__ == "__main__":
    main()
