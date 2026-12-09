"""P17 lab · TinyStories, downloaded, checked, tokenized and cached (provided, nothing to write).

    python tinystories.py                        # 259 MB downloaded, 150,000 stories encoded
    python tinystories.py --stories 529930       # the whole first shard (for Kaggle)
    python tinystories.py --root ~/data/tinystories

The data (P17 §6): TinyStories (R. Eldan and Y. Li, 2023, arXiv 2305.07759), short stories
written by GPT-3.5 and GPT-4 with the vocabulary of a small child; licence CDLA-Sharing-1.0.
We take the Parquet files of the Hugging Face dataset ``roneneldan/TinyStories`` at a pinned
revision: the first of the four training shards (529,930 stories) and the validation file
(21,990 stories), each checked by its SHA-256.

The tokenizer is a byte-level BPE (workbookIA B2) of 4,096 tokens, trained here, with the
``tokenizers`` library, on the first 50,000 training stories; ``<|endoftext|>`` (id 0) ends
every story. The token ids are written as raw uint16 arrays, read later with ``np.memmap``:

    <root>/train.bin   the first --stories training stories, one after the other
    <root>/val.bin     the 21,990 validation stories
    <root>/tokenizer.json, <root>/meta.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
BASE = f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REVISION}/data"
FILES = {
    "train": (
        "train-00000-of-00004-2d5a1467fff1081b.parquet",
        "77cf780cebe52b6e83e3a2ac84bc56d8059363113e41d17a023f1d8b2ed0fc0b",
    ),
    "val": (
        "validation-00000-of-00001-869c898b519ad725.parquet",
        "33406a6206554cfc279c29c11f4df51528af487aa1a602b075566fc83c49dcab",
    ),
}
DEFAULT_ROOT = Path("/data/tinystories")
EOS = "<|endoftext|>"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(root: Path, split: str) -> Path:
    """Download one Parquet file once (``.part`` while it downloads) and check its SHA-256."""
    name, expected = FILES[split]
    path = root / f"tinystories-{split}.parquet"
    if not path.exists():
        partial = path.with_suffix(".part")
        print(f"downloading {BASE}/{name}")
        with urllib.request.urlopen(f"{BASE}/{name}", timeout=60) as response:
            with open(partial, "wb") as out:
                shutil.copyfileobj(response, out, length=1 << 20)
        partial.replace(path)
    if sha256_of(path) != expected:
        raise SystemExit(f"SHA-256 mismatch for {path}: delete it and download again")
    print(f"{path.name}: {path.stat().st_size:,} bytes, SHA-256 OK")
    return path


def train_tokenizer(texts: list[str], vocab_size: int) -> Tokenizer:
    """A byte-level BPE (the scheme of GPT-2), with <|endoftext|> as token 0."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOS],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def encode(tok: Tokenizer, texts: list[str], path: Path) -> int:
    """Encode the stories, each followed by <|endoftext|>, into a uint16 file; return the count."""
    eos = tok.token_to_id(EOS)
    n_tokens = 0
    with open(path, "wb") as out:
        for start in range(0, len(texts), 10_000):  # by chunks, to bound the memory
            ids = []
            for e in tok.encode_batch(texts[start : start + 10_000]):
                ids.extend(e.ids)
                ids.append(eos)
            np.asarray(ids, dtype=np.uint16).tofile(out)
            n_tokens += len(ids)
    return n_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--stories", type=int, default=150_000, help="training stories to encode")
    parser.add_argument("--vocab", type=int, default=4096)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)

    train_texts = pq.read_table(download(args.root, "train")).column("text").to_pylist()
    val_texts = pq.read_table(download(args.root, "val")).column("text").to_pylist()
    print(f"stories: {len(train_texts):,} in the training shard, {len(val_texts):,} for validation")

    t0 = time.perf_counter()
    tok = train_tokenizer(train_texts[:50_000], args.vocab)
    tok.save(str(args.root / "tokenizer.json"))
    print(f"tokenizer: {tok.get_vocab_size()} tokens, trained in {time.perf_counter() - t0:.1f} s")
    example = "Once upon a time, there was a little girl named Lily."
    print(f"example: {tok.encode(example).tokens}")

    t0 = time.perf_counter()
    chosen = train_texts[: args.stories]
    n_train = encode(tok, chosen, args.root / "train.bin")
    n_val = encode(tok, val_texts, args.root / "val.bin")
    chars = sum(len(t) for t in chosen)
    meta = {
        "revision": REVISION,
        "vocab_size": tok.get_vocab_size(),
        "train_stories": len(chosen),
        "train_tokens": n_train,
        "val_stories": len(val_texts),
        "val_tokens": n_val,
        "chars_per_token": round(chars / (n_train - len(chosen)), 3),
    }
    (args.root / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"encoded in {time.perf_counter() - t0:.1f} s: {json.dumps(meta)}")


if __name__ == "__main__":
    main()
