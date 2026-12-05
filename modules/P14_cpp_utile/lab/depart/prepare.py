"""Turn the 378 validation photos into a stream of camera frames (P14 lab, step F).

    python prepare.py                         # images from /data/trivision/images (P08)
    python prepare.py --images other/images

Writes data/frames.u8 (the frames, 384 x 512 x 3 bytes each, one after the other, as a
camera would send them) and data/frames.txt (the count, the height and the width, then the
label of each frame). The frames are the photos decoded by Pillow, before any resizing:
both infer.py (Python) and trivision_infer (C++) start from these same bytes.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
HEIGHT, WIDTH = 384, 512


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images", type=Path, default=Path("/data/trivision/images"))
    split = Path(__file__).with_name("trivision_split.csv")
    parser.add_argument("--split", type=Path, default=split)
    parser.add_argument("--out", type=Path, default=Path("data/frames"))
    args = parser.parse_args()
    with open(args.split, newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == "val"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    labels = []
    with open(args.out.with_suffix(".u8"), "wb") as frames:
        for row in rows:
            with Image.open(args.images / row["file"]) as image:
                pixels = np.asarray(image.convert("RGB"))  # (H, W, 3) uint8, C order
            if pixels.shape != (HEIGHT, WIDTH, 3):
                raise SystemExit(f"{row['file']}: shape {pixels.shape}, expected (384, 512, 3)")
            frames.write(pixels.tobytes())
            labels.append(CLASSES.index(row["label"]))
    args.out.with_suffix(".txt").write_text(
        f"{len(labels)} {HEIGHT} {WIDTH}\n" + "\n".join(map(str, labels)) + "\n"
    )
    size = args.out.with_suffix(".u8").stat().st_size
    print(f"{args.out}.u8: {len(labels)} frames {WIDTH}x{HEIGHT}, {size / 1e6:.1f} MB")
    print(f"{args.out}.txt: labels per class {np.bincount(labels, minlength=6).tolist()}")


if __name__ == "__main__":
    main()
