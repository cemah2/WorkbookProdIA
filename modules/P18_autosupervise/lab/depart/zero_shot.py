"""P18 lab · Zero-shot classification of TriVision with an image-text model (provided).

    python zero_shot.py --model clip-b32               # after: python embed.py --model clip-b32
    python zero_shot.py --model siglip2-base           # after: python embed.py --model siglip2-base

No training image, no label: the head of the classifier is built from WORDS. For each set of
prompts below, each class gets one or several sentences; the text encoder turns them into
vectors, YOUR kata ``prompt_ensemble`` (P18.6) makes one direction per class, and each
validation image goes to the class whose direction has the largest cosine with its embedding
(the image embeddings come from ``embed.py``). The four prompt sets were written BEFORE
looking at any result, and all four are reported: picking the best one on the validation
images, then quoting its validation accuracy, would be optimistic (P16).

Printed: the accuracy of each prompt set, then the confusion matrix of the set chosen in
advance, "a photo of {}." (rows: true class, columns: predicted class): showing the matrix of
the best set would already be a choice made on the validation images.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "katas"))

from contrastive import prompt_ensemble  # noqa: E402  (your kata P18.6)
from embed import MODELS, download, pooled  # noqa: E402
from trivision_data import CLASSES  # noqa: E402

TEMPLATES = (
    "a photo of {}.",
    "a close-up photo of {}.",
    "a photo of a piece of {}.",
    "a photo of {} waste.",
    "a photo of {} on a white background.",
    "a cropped photo of {}.",
    "a bright photo of {}.",
    "{} for recycling.",
)
DESCRIPTIONS = {
    "cardboard": "a photo of a cardboard box or a piece of cardboard",
    "glass": "a photo of a glass bottle or a glass jar",
    "metal": "a photo of a metal can or a piece of aluminum",
    "paper": "a photo of a sheet of paper, a newspaper or a paper bag",
    "plastic": "a photo of a plastic bottle or a plastic container",
    "trash": "a photo of non-recyclable trash such as a wrapper, a tissue or food packaging",
}
PROMPT_SETS = {
    "class name only": {c: [c] for c in CLASSES},
    "a photo of {}.": {c: [TEMPLATES[0].format(c)] for c in CLASSES},
    "8 templates (ensemble)": {c: [t.format(c) for t in TEMPLATES] for c in CLASSES},
    "descriptions": {c: [DESCRIPTIONS[c]] for c in CLASSES},
}


def load_text_side(name: str):
    """The model (its text encoder is used) and its tokenizer, at the revision of embed.py."""
    from transformers import AutoModel, AutoTokenizer  # noqa: PLC0415

    path = download(name)
    return AutoModel.from_pretrained(path).eval(), AutoTokenizer.from_pretrained(path)


def text_embeddings(name: str, model, tokenizer, prompts: dict[str, list[str]]) -> torch.Tensor:
    """(C, T, D): the text embedding of each prompt of each class (T prompts per class)."""
    flat = [p for c in CLASSES for p in prompts[c]]
    # SigLIP was trained on texts padded to 64 tokens: pad the same way
    padding = "max_length" if MODELS[name][3] == "siglip" else True
    tokens = tokenizer(flat, padding=padding, max_length=64, truncation=True, return_tensors="pt")
    with torch.inference_mode():
        vectors = pooled(model.get_text_features(**tokens)).float().clone()
    return vectors.view(len(CLASSES), -1, vectors.shape[-1])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", choices=["clip-b32", "siglip2-base"], default="clip-b32")
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings"))
    args = parser.parse_args()

    saved = torch.load(args.embeddings / f"{args.model}.pt", weights_only=True)
    images = F.normalize(saved["val"], dim=1)
    labels = saved["val_labels"]
    model, tokenizer = load_text_side(args.model)
    results = {}
    for set_name, prompts in PROMPT_SETS.items():
        vectors = text_embeddings(args.model, model, tokenizer, prompts)
        head = prompt_ensemble(vectors)  # (C, D), rows of norm 1
        pred = (images @ head.T).argmax(dim=1)
        results[set_name] = (float((pred == labels).float().mean()), pred)
        print(f"{set_name:24s}: zero-shot validation accuracy {results[set_name][0]:6.1%}")
    chosen = "a photo of {}."  # fixed before any measurement
    pred = results[chosen][1]
    print(f"\nconfusion matrix of '{chosen}' (rows: true class, columns: predicted class)")
    print(" " * 10 + "".join(f"{c[:6]:>8s}" for c in CLASSES))
    for i, c in enumerate(CLASSES):
        row = [int(((labels == i) & (pred == j)).sum()) for j in range(len(CLASSES))]
        print(f"{c:10s}" + "".join(f"{n:8d}" for n in row))


if __name__ == "__main__":
    main()
