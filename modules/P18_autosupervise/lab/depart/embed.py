"""P18 lab · Embeddings of the TriVision photos by pre-trained foundation models (provided).

    python embed.py --model dinov2-small      # 88 MB of weights, ≈ 3 min on the VM dev
    python embed.py --model clip-b32          # 605 MB, ≈ 2 min (the CLIP of workbookIA B1)
    python embed.py --model siglip2-base      # 1.5 GB, ≈ 10 min (optional)
    python embed.py --model dinov2-small --limit 64   # smoke test: 64 images per part
    python embed.py --model dinov2-base               # on Kaggle (GPU): 346 MB, then dinov2-large

Each model is downloaded ONCE from the Hugging Face Hub at a FIXED revision (a commit hash:
the files cannot change under our feet), only its weights and its configuration, into the
Hugging Face cache (``~/.cache/huggingface``, or ``$HF_HOME``); the weights are never copied
into your repository. The weights are safetensors files, except OpenAI's CLIP, published only
as a PyTorch file (``pytorch_model.bin``, a pickle): it comes from OpenAI's own account, and
transformers reads it with ``torch.load(weights_only=True)``, which refuses to run code.

For each part (train, val, test), every original photo (512 × 384) goes through the model's
own preprocessing (resize, center crop to 224 × 224, normalization: ``AutoImageProcessor``),
then the frozen model, in inference mode. Kept: one vector per image,
- DINOv2: the ``CLS`` token after the final layer norm (``pooler_output``, 384 values);
- CLIP and SigLIP 2: the image embedding in the space shared with the texts (512 and 768
  values), the one ``zero_shot.py`` compares with the class prompts.
Written to ``embeddings/<model>.pt``: the features of each part, their labels, and where
they come from (repository, revision, licence, seconds).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from trivision_data import DEFAULT_DATA, image_files, pick_device  # noqa: E402

# repository, revision (commit), licence, kind, weights file — checked on the Hub on 9 December 2026
MODELS = {
    "dinov2-small": (
        "facebook/dinov2-small",
        "ed25f3a31f01632728cabb09d1542f84ab7b0056",
        "Apache-2.0",
        "ssl",
        "model.safetensors",
    ),
    "clip-b32": (
        "openai/clip-vit-base-patch32",
        "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268",
        "MIT (openai/CLIP); research use (model card)",
        "clip",
        "pytorch_model.bin",
    ),
    "siglip2-base": (
        "google/siglip2-base-patch16-224",
        "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
        "Apache-2.0",
        "siglip",
        "model.safetensors",
    ),
    # bigger, for the GPU of Kaggle (lab step H)
    "dinov2-base": (
        "facebook/dinov2-base",
        "f9e44c814b77203eaa57a6bdbbd535f21ede1415",
        "Apache-2.0",
        "ssl",
        "model.safetensors",
    ),
    "dinov2-large": (
        "facebook/dinov2-large",
        "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
        "Apache-2.0",
        "ssl",
        "model.safetensors",
    ),
}
# configuration and tokenizer files; the weights file is chosen per model above
FILES = [
    "config.json",
    "preprocessor_config.json",
    "tokenizer*",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
]


def download(name: str) -> Path:
    """The local folder of the model: downloaded the first time, then read from the cache."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from huggingface_hub.utils import disable_progress_bars  # noqa: PLC0415

    disable_progress_bars()
    repo, revision, _, _, weights = MODELS[name]
    return Path(snapshot_download(repo, revision=revision, allow_patterns=[*FILES, weights]))


def load(name: str, device: torch.device):
    """(model, image processor, function: pixel_values -> embeddings) for one model."""
    from transformers import AutoImageProcessor, AutoModel  # noqa: PLC0415

    path = download(name)
    kind = MODELS[name][3]
    model = AutoModel.from_pretrained(path).eval().to(device)
    processor = AutoImageProcessor.from_pretrained(path)
    if kind == "ssl":
        return model, processor, lambda pixels: model(pixel_values=pixels.to(device)).pooler_output
    return (
        model,
        processor,
        lambda pixels: pooled(model.get_image_features(pixel_values=pixels.to(device))),
    )


def pooled(output) -> torch.Tensor:
    """The embedding: transformers 5 returns an output object, transformers 4 a tensor (Kaggle)."""
    return getattr(output, "pooler_output", output)


def embed_part(files: list[Path], processor, forward, batch_size: int = 32) -> torch.Tensor:
    from PIL import Image  # noqa: PLC0415

    out = []
    for i in range(0, len(files), batch_size):
        images = []
        for f in files[i : i + batch_size]:
            with Image.open(f) as image:
                images.append(image.convert("RGB"))
        pixels = processor(images=images, return_tensors="pt")["pixel_values"]
        with torch.inference_mode():
            out.append(forward(pixels).float().cpu())
        print(f"\r  {min(i + batch_size, len(files))}/{len(files)}", end="", flush=True)
    print()
    return torch.cat(out).clone()  # clone: a normal tensor, not an inference tensor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=Path("embeddings"))
    parser.add_argument("--limit", type=int, help="only the first N images of each part (test)")
    parser.add_argument("--device", default="auto", help="auto (GPU if any), cpu or cuda")
    args = parser.parse_args()

    torch.manual_seed(0)
    repo, revision, licence, _, _ = MODELS[args.model]
    print(f"{args.model}: {repo} at revision {revision[:12]} (licence {licence})")
    device = pick_device(args.device)
    model, processor, forward = load(args.model, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{n_params / 1e6:.1f} M parameters")
    saved = {"model": repo, "revision": revision, "licence": licence, "parameters": n_params}
    started = time.perf_counter()
    for part in ("train", "val", "test"):
        files, labels = image_files(part, args.data)
        if args.limit:
            files, labels = files[: args.limit], labels[: args.limit]
        print(f"{part}: {len(files)} images")
        saved[part] = embed_part(files, processor, forward)
        saved[f"{part}_labels"] = labels
    saved["seconds"] = round(time.perf_counter() - started, 1)
    n_images = sum(len(saved[p]) for p in ("train", "val", "test"))
    print(
        f"{n_images} images in {saved['seconds']:.0f} s "
        f"({n_images / saved['seconds']:.1f} images/s); "
        f"one embedding: {saved['train'].shape[1]} values"
    )
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = f"-limit{args.limit}" if args.limit else ""
    path = args.out / f"{args.model}{suffix}.pt"
    torch.save(saved, path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
