"""P18 lab · What a masked autoencoder sees and rebuilds, on TriVision photos (provided).

    python mae_demo.py                 # writes figures/mae.png and prints the losses

The model is the MAE of K. He et al. (2022), ViT-B/16 pre-trained on ImageNet WITHOUT labels,
as published by Meta on the Hugging Face Hub (``facebook/vit-mae-base``, Apache-2.0, 448 MB,
downloaded once at a fixed revision, safetensors only). It never saw TriVision.

It uses YOUR katas ``patchify``, ``unpatchify``, ``random_masking`` and ``mae_loss`` (P18.8):
- the model masks with a noise we give it; your ``random_masking`` with the same noise must
  return the same mask (checked);
- your ``mae_loss`` on the model's prediction must equal the loss the model computes (checked);
- your ``patchify`` and ``unpatchify`` build the pictures: the masked input, the
  reconstruction, and the reconstruction pasted around the visible patches.
Then the same images with 50 %, 75 % and 90 % of the patches hidden: the error grows.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "katas"))

from masking import mae_loss, patchify, random_masking, unpatchify  # noqa: E402  (your kata P18.8)
from trivision_data import CLASSES, DEFAULT_DATA, image_files  # noqa: E402

REPO, REVISION = "facebook/vit-mae-base", "25b184bea5538bf5c4c852c79d221195fdd2778d"
FILES = ["config.json", "preprocessor_config.json", "model.safetensors"]


def main() -> None:  # noqa: PLR0915 (a script: one long, linear main)
    import argparse  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()

    from huggingface_hub import snapshot_download  # noqa: PLC0415
    from huggingface_hub.utils import disable_progress_bars  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415
    from transformers import AutoImageProcessor, ViTMAEForPreTraining  # noqa: PLC0415

    disable_progress_bars()
    path = snapshot_download(REPO, revision=REVISION, allow_patterns=FILES)
    model = ViTMAEForPreTraining.from_pretrained(path).eval()
    processor = AutoImageProcessor.from_pretrained(path)
    files, labels = image_files("val", args.data)
    picks = [int(torch.nonzero(labels == c)[0]) for c in (0, 1, 2, 4)]  # one per class
    images = []
    for i in picks:
        with Image.open(files[i]) as image:
            images.append(image.convert("RGB"))
    pixels = processor(images=images, return_tensors="pt")["pixel_values"]  # (4, 3, 224, 224)
    mean = torch.tensor(processor.image_mean).view(1, 3, 1, 1)
    std = torch.tensor(processor.image_std).view(1, 3, 1, 1)
    p = model.config.patch_size
    length = (224 // p) ** 2
    noise = torch.rand(len(picks), length, generator=torch.Generator().manual_seed(0))

    for ratio in (0.75, 0.5, 0.9):
        model.config.mask_ratio = ratio  # the embeddings read it at each call
        with torch.inference_mode():
            out = model(pixel_values=pixels, noise=noise)
        _, my_mask, _ = random_masking(torch.zeros(len(picks), length, 1), ratio, noise=noise)
        mine = mae_loss(
            out.logits, patchify(pixels, p), out.mask, norm_pix=model.config.norm_pix_loss
        )
        print(
            f"mask ratio {ratio:.2f}: {int(out.mask[0].sum())}/{length} patches hidden; "
            f"same mask as yours: {torch.equal(my_mask, out.mask)}; loss of the model "
            f"{float(out.loss):.4f}, your mae_loss {float(mine):.4f}"
        )
        if ratio == 0.75:
            kept = out

    mask = kept.mask.unsqueeze(-1)  # (B, L, 1), 1 = hidden
    target = patchify(pixels, p)
    masked = unpatchify(target * (1 - mask), p, 224, 224)
    rebuilt = unpatchify(kept.logits, p, 224, 224)
    pasted = unpatchify(target * (1 - mask) + kept.logits * mask, p, 224, 224)
    columns = {
        "original": pixels,
        "75 % hidden": masked,
        "rebuilt": rebuilt,
        "rebuilt + visible": pasted,
    }

    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig, axes = plt.subplots(len(picks), len(columns), figsize=(8, 2.1 * len(picks)))
    for j, (title, batch) in enumerate(columns.items()):
        shown = (batch * std + mean).clamp(0, 1)
        if title == "75 % hidden":
            shown = shown * (
                1 - unpatchify(mask.expand_as(target), p, 224, 224)
            ) + 0.5 * unpatchify(mask.expand_as(target), p, 224, 224)
        for i in range(len(picks)):
            axes[i, j].imshow(shown[i].permute(1, 2, 0))
            axes[i, j].axis("off")
        axes[0, j].set_title(title, fontsize=9)
    for i, index in enumerate(picks):
        axes[i, 0].text(
            -10, 112, CLASSES[int(labels[index])], rotation=90, va="center", ha="right", fontsize=9
        )
    fig.tight_layout()
    out_path = Path("figures/mae.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=100)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
