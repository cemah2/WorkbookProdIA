"""P15 lab · YOUR ResNet-18 (P15.5) with the real ImageNet weights of torchvision, and its FLOPs.

    python check_resnet18.py                    # downloads the weights once (44.7 MB)
    python check_resnet18.py --weights-dir ~/models

1. builds your ``resnet18()`` and torchvision's, loads the same ImageNet weights into both
   (``strict=True``: every key must match) and counts the parameters;
2. classifies 16 CIFAR-10 test images, enlarged to 224×224, with both models: the logits
   must be identical (up to rounding) and the predictions too;
3. counts the operations of one forward pass at 224×224 with PyTorch's ``FlopCounterMode``,
   to compare with Table 1 of the paper ("1.8×10^9 FLOPs" for 18 layers).

The weights: ``resnet18-f37072fd.pth`` (torchvision's ``ResNet18_Weights.IMAGENET1K_V1``,
BSD-3-Clause license, trained by the torchvision team, not by the authors of the paper),
pinned by its SHA-256 and loaded with ``weights_only=True`` (no pickle code executed).
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.flop_counter import FlopCounterMode

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "katas"))  # your katas
sys.path.insert(0, str(HERE))

from cifar10 import CLASSES, load_cifar10  # noqa: E402
from resnet import count_parameters, resnet18  # noqa: E402  (P15.5)

URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet statistics


def download_weights(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / URL.rsplit("/", 1)[1]
    if not path.exists():
        partial = path.with_suffix(".part")
        print(f"downloading {URL}")
        with urllib.request.urlopen(URL, timeout=60) as response, open(partial, "wb") as out:
            shutil.copyfileobj(response, out, length=1 << 20)
        partial.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"SHA-256 mismatch for {path}: delete it and download again")
    print(f"{path.name}: {path.stat().st_size:,} bytes, SHA-256 OK")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights-dir", default="models")
    parser.add_argument("--data", default="data", help="folder of cifar10.py's cache")
    args = parser.parse_args()

    state = torch.load(download_weights(Path(args.weights_dir)), weights_only=True)
    mine, oracle = resnet18(), torchvision.models.resnet18()
    mine.load_state_dict(state, strict=True)
    oracle.load_state_dict(state, strict=True)
    mine.eval()
    oracle.eval()
    print(
        f"parameters: yours {count_parameters(mine):,}, torchvision "
        f"{sum(p.numel() for p in oracle.parameters()):,}"
    )

    data = load_cifar10(args.data)
    x = torch.from_numpy(data["x_test"][:16]).permute(0, 3, 1, 2).float() / 255
    x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
    x = (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
    with torch.no_grad():
        a, b = mine(x), oracle(x)
    print(f"logits {tuple(a.shape)}: max |yours - torchvision| = {(a - b).abs().max().item():.3g}")
    same = (a.argmax(1) == b.argmax(1)).sum().item()
    print(f"same ImageNet class predicted for {same}/16 images")
    names = torchvision.models.ResNet18_Weights.IMAGENET1K_V1.meta["categories"]
    for i in range(4):
        print(f"  CIFAR-10 '{CLASSES[data['y_test'][i]]}' → ImageNet '{names[a[i].argmax()]}'")

    counter = FlopCounterMode(display=False)
    with counter, torch.no_grad():
        mine(torch.zeros(1, 3, 224, 224))
    flops = counter.get_total_flops()
    print(f"FlopCounterMode, one 224×224 image: {flops / 1e9:.2f} GFLOP")


if __name__ == "__main__":
    main()
