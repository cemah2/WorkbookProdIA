"""P17 lab · Prove that your NanoLLM is a Llama: same weights, same logits (provided).

    python check_llama.py                 # a random NanoLLM, the size of the lab's
    python check_llama.py --run runs/nano # your trained one

The weights of a NanoLLM are copied, one by one, into ``LlamaForCausalLM`` of Hugging Face
transformers, configured with the same sizes (RMSNorm eps, RoPE base, 8 query heads and 2
key/value heads, SwiGLU width, no bias, tied embeddings). Both models then read the same
random tokens; the script prints the largest gap between their logits, with your attention
(``--attention kata``) and with SDPA. A gap near 1e-5 (float32 rounding) proves the
architecture identical: RMSNorm, SwiGLU, the "rotate half" RoPE and GQA included. This is the
check of P15 §3 ("prove it"), on a language model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from nanollm import Config, NanoLLM
from transformers import LlamaConfig, LlamaForCausalLM

NAMES = {  # NanoLLM -> transformers, inside model.layers.<i>.
    "attention.wq": "self_attn.q_proj",
    "attention.wk": "self_attn.k_proj",
    "attention.wv": "self_attn.v_proj",
    "attention.wo": "self_attn.o_proj",
    "feed_forward.w1": "mlp.gate_proj",
    "feed_forward.w3": "mlp.up_proj",
    "feed_forward.w2": "mlp.down_proj",
    "attention_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
}


def to_llama(model: NanoLLM) -> LlamaForCausalLM:
    cfg = model.cfg
    llama_cfg = LlamaConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.dim,
        intermediate_size=cfg.hidden_dim,
        num_hidden_layers=cfg.n_layers,
        num_attention_heads=cfg.n_heads,
        num_key_value_heads=cfg.n_kv_heads,
        max_position_embeddings=cfg.max_seq_len,
        rms_norm_eps=cfg.norm_eps,
        rope_theta=cfg.rope_base,
        hidden_act="silu",
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=True,
    )
    llama = LlamaForCausalLM(llama_cfg).eval()
    state = {
        "model.embed_tokens.weight": model.tok_embeddings.weight,
        "model.norm.weight": model.norm.weight,
    }
    for name, tensor in model.state_dict().items():
        if name.startswith("layers."):
            _, i, rest = name.split(".", 2)
            module, leaf = rest.rsplit(".", 1)
            state[f"model.layers.{i}.{NAMES[module]}.{leaf}"] = tensor
    missing, unexpected = llama.load_state_dict(state, strict=False)
    if unexpected or set(missing) - {"lm_head.weight"}:  # lm_head is tied to embed_tokens
        raise SystemExit(f"weights not matched: missing {missing}, unexpected {unexpected}")
    return llama


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--run", type=Path, help="folder written by train.py (default: a random model)"
    )
    args = parser.parse_args()
    torch.manual_seed(0)
    ids = torch.randint(1, 4096, (2, 64))
    for attention in ("kata", "sdpa"):
        if args.run:
            model = NanoLLM.load(args.run, attention=attention).eval()
        else:
            torch.manual_seed(0)
            model = NanoLLM(Config(attention=attention)).eval()
        llama = to_llama(model)
        with torch.no_grad():
            mine, theirs = model(ids), llama(ids).logits
        gap = (mine - theirs).abs().max().item()
        print(
            f"attention={attention}: logits {tuple(mine.shape)}, largest gap with LlamaForCausalLM "
            f"{gap:.2e} (logits between {theirs.min().item():.2f} and {theirs.max().item():.2f})"
        )
    print(
        f"LlamaForCausalLM: {sum(p.numel() for p in llama.parameters()):,} parameters (tied), "
        f"NanoLLM: {model.num_params(non_embedding=False):,}"
    )


if __name__ == "__main__":
    main()
