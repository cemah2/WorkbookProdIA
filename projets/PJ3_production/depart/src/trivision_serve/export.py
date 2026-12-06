"""Export the PJ2 model to ONNX, check it against PyTorch, and start its model folder (J1).

    uv run python -m trivision_serve.export --weights best.pt --out artifacts/fp32

``best.pt`` is the checkpoint of your final PJ2 run (ResNet-18, 6 classes, 128 x 96). The
exported graph is the one of P11: it receives the camera's uint8 pixels ``images``
(N, 3, 96, 128), N free, does the conversion and the ImageNet normalization itself
(``Deployable``), and returns the ``logits`` (N, 6). A MODEL FOLDER is what a release
ships; this command writes:
- ``model.onnx``: the graph and its weights, in one file;
- ``reference.npz``: the drift reference (copied from data/, data.py);
- ``export.json``: the lineage (the SHA-256 of best.pt, its epoch and validation accuracy,
  the PJ2 run, the versions of the tools) and the parity with PyTorch on 64 validation
  images. The release gate copies it into the manifest of the model.
"""

import argparse
import json
import shutil
import time
import warnings
from pathlib import Path

import numpy as np

from trivision_serve import CLASSES, SHAPE
from trivision_serve.data import file_sha256, load_images

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))  # the normalization of the weights


def deployable(weights: Path):
    """ResNet-18 with the 6-class head of PJ2 and the weights of ``weights``, wrapped so that
    it receives uint8 images; in eval mode. Also returns the checkpoint's metadata."""
    import torch
    from torch import nn
    from torchvision.models import resnet18

    class Deployable(nn.Module):
        """uint8 images (N, 3, H, W) -> logits: conversion, normalization, then the network."""

        def __init__(self, net: nn.Module) -> None:
            super().__init__()
            self.net = net
            self.register_buffer("mean", torch.tensor(IMAGENET[0]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor(IMAGENET[1]).view(1, 3, 1, 1))

        def forward(self, images: torch.Tensor) -> torch.Tensor:
            return self.net((images.float() / 255 - self.mean) / self.std)

    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)  # no code runs
    state = checkpoint["model"] if "model" in checkpoint else checkpoint
    net = resnet18(num_classes=len(CLASSES))
    net.load_state_dict(state)
    meta = {k: checkpoint[k] for k in ("epoch", "val_accuracy") if k in checkpoint}
    run = ((checkpoint.get("config") or {}).get("run") or {}).get("name")
    if run:
        meta["pj2_run"] = run
    return Deployable(net).eval(), meta


def export_onnx(model, path: Path) -> float:
    """Export with a free batch dimension (P11 §2); return the seconds it took."""
    import torch

    example = torch.randint(0, 256, (2, *SHAPE), dtype=torch.uint8)
    started = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the exporter's FutureWarnings say nothing about us
        torch.onnx.export(
            model,
            (example,),
            path,
            input_names=["images"],
            output_names=["logits"],
            dynamic_shapes=({0: torch.export.Dim("batch")},),
            dynamo=True,
            external_data=False,  # one file: no .data file to forget in a release
            verbose=False,
        )
    return time.perf_counter() - started


def parity(model, path: Path, images: np.ndarray) -> dict:
    """Largest absolute difference of the logits, and agreement of the classes, PyTorch vs ORT."""
    import onnxruntime as ort
    import torch

    with torch.inference_mode():
        expected = model(torch.from_numpy(images)).numpy()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got = session.run(None, {"images": images})[0]
    return {
        "images": len(images),
        "max_abs": float(np.abs(got - expected).max()),
        "agreement": float((got.argmax(1) == expected.argmax(1)).mean()),
    }


def main() -> None:
    import onnx
    import onnxruntime
    import torch

    parser = argparse.ArgumentParser(description="best.pt -> a model folder with model.onnx")
    parser.add_argument("--weights", type=Path, required=True, help="best.pt of your PJ2 run")
    parser.add_argument("--out", type=Path, required=True, help="the model folder to create")
    parser.add_argument("--data", type=Path, default=Path("data"), help="written by data.py")
    args = parser.parse_args()
    if (args.out / "model.onnx").exists():
        parser.error(f"{args.out}/model.onnx exists: choose another folder (never overwrite)")
    args.out.mkdir(parents=True, exist_ok=True)

    model, meta = deployable(args.weights)
    seconds = export_onnx(model, args.out / "model.onnx")
    shutil.copy(args.data / "reference.npz", args.out / "reference.npz")
    images, _ = load_images(args.data / "val.npz")
    check = parity(model, args.out / "model.onnx", images[:64])
    source = json.loads((args.data / "source.json").read_text(encoding="utf-8"))
    lineage = {
        "kind": "export",
        "weights": str(args.weights),
        "weights_sha256": file_sha256(args.weights),
        **meta,
        "cache_sha256": source["cache_sha256"],
        "precision": "fp32",
        "versions": {
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": onnxruntime.__version__,
        },
        "parity_with_torch": check,
    }
    (args.out / "export.json").write_text(json.dumps(lineage, indent=2) + "\n", encoding="utf-8")
    size = (args.out / "model.onnx").stat().st_size / 1e6
    print(f"{args.out}/model.onnx: {size:.1f} MB, exported in {seconds:.1f} s "
          f"(torch {torch.__version__}, dynamo exporter)")  # fmt: skip
    print(f"parity with PyTorch on {check['images']} validation images: max_abs "
          f"{check['max_abs']:.1e}, agreement {check['agreement']:.3f}")  # fmt: skip
    print(f"lineage in {args.out}/export.json (weights SHA-256 {lineage['weights_sha256'][:12]}…)")


if __name__ == "__main__":
    main()
