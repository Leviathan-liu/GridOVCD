"""Verify S2Looking's combined test masks against both directional annotations."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def foreground(path):
    with Image.open(path) as im:
        if im.size != (1024, 1024):
            raise ValueError(f"Unexpected mask size at {path}")
        rgb = np.asarray(im.convert("RGB"))
    return (rgb[..., 0] | rgb[..., 1] | rgb[..., 2]) != 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="S2Looking/test")
    root = parser.parse_args().data_root
    groups = [{p.name for p in (root / folder).glob("*.png")}
              for folder in ("Image1", "Image2", "label", "label1", "label2")]
    if len(groups[0]) != 1000 or any(group != groups[0] for group in groups[1:]):
        raise SystemExit("Expected 1000 matching PNGs in all five folders")
    positives = 0
    for i, key in enumerate(sorted(groups[0]), 1):
        mask, a, b = (foreground(root / folder / key) for folder in ("label", "label1", "label2"))
        errors = int(np.count_nonzero(mask != (a | b)))
        if errors:
            raise SystemExit(f"{key}: {errors} pixels disagree with the union")
        positives += int(mask.sum())
        if i % 100 == 0:
            print(f"Checked {i}/1000 pairs", flush=True)
    if positives != 12693468:
        raise SystemExit(f"Unexpected foreground total: {positives}")
    print("S2LOOKING_OK 1000 pairs,", positives, "positive pixels, 0 differences")


if __name__ == "__main__":
    main()
