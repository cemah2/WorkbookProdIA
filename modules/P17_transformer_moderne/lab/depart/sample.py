"""P17 lab · Let a trained NanoLLM write, with YOUR generate (P17.8) and its KV cache (provided).

    python sample.py runs/nano --prompt "Once upon a time" --tokens 120
    python sample.py runs/nano --temperature 0      # greedy: always the most probable token

Sampling (workbookIA B3, §203.9): temperature 0.8 and top-k 50 by default; ``--seed`` fixes
the draws. The text stops at the first <|endoftext|> (the end of a story).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from nanollm import HERE, NanoLLM
from tokenizers import Tokenizer

sys.path.insert(0, str(HERE.parent / "katas"))
from kv_cache import generate  # noqa: E402  (P17.8)

DEFAULT_DATA = Path("/data/tinystories")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path, help="folder written by train.py")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="folder of tokenizer.json")
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    tok = Tokenizer.from_file(str(args.data / "tokenizer.json"))
    model = NanoLLM.load(args.run).eval()
    eos = tok.token_to_id("<|endoftext|>")
    generator = torch.Generator().manual_seed(args.seed)
    prompt = torch.tensor([tok.encode(args.prompt).ids])
    n_new = min(args.tokens, model.cfg.max_seq_len - prompt.shape[1])
    for i in range(args.samples):
        ids = generate(
            model,
            prompt,
            n_new,
            temperature=args.temperature,
            top_k=args.top_k,
            generator=generator,
        )[0].tolist()
        if eos in ids:
            ids = ids[: ids.index(eos)]
        print(f"--- sample {i + 1}\n{tok.decode(ids)}\n")


if __name__ == "__main__":
    main()
