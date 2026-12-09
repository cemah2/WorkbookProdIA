"""P17 lab · Train a NanoLLM on TinyStories (provided, nothing to write).

    python train.py --out runs/nano                       # the fast mode: 6 layers, 3.3 M tokens
    python train.py --out runs/nano --tokens 20e6         # longer
    python train.py --out runs/k --device cuda --amp      # on a Kaggle T4 (float16, P09 §3)

The recipe of workbookIA B3 (§203.8), unchanged: AdamW (weight decay 0.1 on the matrices only,
β2 = 0.95), linear warmup then cosine down to a tenth of the learning rate, gradient clipping
at 1.0. A batch is ``--batch`` random windows of ``--seq-len`` tokens of ``train.bin``, and
their targets shifted by one token. Every ``--eval-every`` steps, the loss is measured on the
same ``--eval-tokens`` tokens of ``val.bin`` (the beginning of the file, cut into windows):
the validation loss L, in nats per token, and the perplexity e^L.

Output: ``<out>/log.csv`` (step, tokens, lr, train_loss, val_loss, val_ppl, seconds),
``<out>/config.json`` and ``<out>/model.pt`` (the weights), and a last line ``RESULT {...}``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from nanollm import Config, NanoLLM

DEFAULT_DATA = Path("/data/tinystories")


def get_batch(data: np.ndarray, batch: int, seq_len: int, rng: np.random.Generator):
    """Random windows of ``data`` (uint16 ids) and their targets shifted by one token."""
    starts = rng.integers(0, len(data) - seq_len - 1, size=batch)
    x = np.stack([data[s : s + seq_len] for s in starts]).astype(np.int64)
    y = np.stack([data[s + 1 : s + seq_len + 1] for s in starts]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def evaluate(
    model, val: np.ndarray, seq_len: int, eval_tokens: int, device, batch: int = 32
) -> float:
    """Mean cross-entropy (nats per token) on the first ``eval_tokens`` tokens of ``val``."""
    model.eval()
    n_windows = max(1, eval_tokens // seq_len)
    total, count = 0.0, 0
    for start in range(0, n_windows, batch):
        idx = range(start, min(start + batch, n_windows))
        x = torch.from_numpy(
            np.stack([val[i * seq_len : (i + 1) * seq_len] for i in idx]).astype(np.int64)
        )
        y = torch.from_numpy(
            np.stack([val[i * seq_len + 1 : (i + 1) * seq_len + 1] for i in idx]).astype(np.int64)
        )
        logits = model(x.to(device))
        total += F.cross_entropy(
            logits.float().flatten(0, 1), y.to(device).flatten(), reduction="sum"
        ).item()
        count += y.numel()
    model.train()
    return total / count


def lr_at(step: int, total: int, peak: float, warmup: int) -> float:
    """Linear warmup over ``warmup`` steps, then cosine from ``peak`` to ``peak / 10``."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def train(args: argparse.Namespace) -> dict:  # noqa: PLR0915 (one readable loop)
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    meta = json.loads((args.data / "meta.json").read_text())
    train_data = np.memmap(args.data / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(args.data / "val.bin", dtype=np.uint16, mode="r")
    cfg = Config(
        vocab_size=meta["vocab_size"],
        dim=args.dim,
        n_layers=args.layers,
        n_heads=args.heads,
        n_kv_heads=args.kv_heads,
        max_seq_len=args.seq_len,
        attention=args.attention,
    )
    model = NanoLLM(cfg).to(device)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr,
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    tokens_per_step = args.batch * args.seq_len
    total_steps = max(1, int(args.tokens) // tokens_per_step)
    warmup = max(1, int(args.warmup * total_steps))
    rng = np.random.default_rng(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    n_params, n_all = model.num_params(), model.num_params(non_embedding=False)
    print(
        f"NanoLLM: {n_params:,} parameters without the embeddings ({n_all:,} in all), "
        f"dim {cfg.dim}, {cfg.n_layers} layers, {cfg.n_heads} heads, {cfg.n_kv_heads} kv heads, "
        f"SwiGLU {cfg.hidden_dim}"
    )
    print(
        f"training: {total_steps} steps of {tokens_per_step:,} tokens = "
        f"{total_steps * tokens_per_step:,} "
        f"tokens, {torch.get_num_threads()} threads, device {device}"
    )
    first = evaluate(model, val_data, args.seq_len, args.eval_tokens, device)
    print(f"step 0: val loss {first:.3f} (ln {cfg.vocab_size} = {math.log(cfg.vocab_size):.3f})")
    rows = [
        dict(
            step=0,
            tokens=0,
            lr=0.0,
            train_loss=float("nan"),
            val_loss=first,
            val_ppl=math.exp(first),
            seconds=0.0,
        )
    ]
    t0 = time.perf_counter()
    running = None
    for step in range(total_steps):
        lr = lr_at(step, total_steps, args.lr, warmup)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = get_batch(train_data, args.batch, args.seq_len, rng)
        x, y = x.to(device), y.to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=args.amp):
            logits = model(x)
            loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        running = loss.item() if running is None else 0.9 * running + 0.1 * loss.item()
        done = step + 1
        if done % args.eval_every == 0 or done == total_steps:
            val = evaluate(model, val_data, args.seq_len, args.eval_tokens, device)
            seconds = time.perf_counter() - t0
            rows.append(
                dict(
                    step=done,
                    tokens=done * tokens_per_step,
                    lr=lr,
                    train_loss=running,
                    val_loss=val,
                    val_ppl=math.exp(val),
                    seconds=seconds,
                )
            )
            print(
                f"step {done:5d}  tokens {done * tokens_per_step:>10,}  lr {lr:.2e}  train "
                f"{running:.3f}  "
                f"val {val:.3f}  ppl {math.exp(val):6.2f}  {done * tokens_per_step / seconds:,.0f} "
                "tokens/s",
                flush=True,
            )
    with open(args.out / "log.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    model.save(args.out)
    result = {
        "params": n_params,
        "params_all": n_all,
        "tokens": total_steps * tokens_per_step,
        "val_loss": round(rows[-1]["val_loss"], 4),
        "val_ppl": round(rows[-1]["val_ppl"], 2),
        "seconds": round(rows[-1]["seconds"], 1),
        "flops": 6 * n_params * total_steps * tokens_per_step,
    }
    print("RESULT " + json.dumps(result))
    return result


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--kv-heads", type=int, default=2)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument(
        "--tokens", type=float, default=3.3e6, help="training tokens (3.3e6: the fast mode)"
    )
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--warmup", type=float, default=0.05, help="share of the steps")
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-tokens", type=int, default=131072)
    p.add_argument("--attention", choices=["sdpa", "kata"], default="sdpa")
    p.add_argument("--device", default="cpu")
    p.add_argument("--amp", action="store_true", help="float16 autocast (CUDA only)")
    p.add_argument("--threads", type=int, default=0, help="0: PyTorch's default")
    p.add_argument("--seed", type=int, default=0)
    return p


if __name__ == "__main__":
    train(parser().parse_args())
