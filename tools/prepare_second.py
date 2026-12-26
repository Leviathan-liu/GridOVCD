"""Build the six GridOVCD masks from SECOND's color-coded change annotations."""
import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

# Directory prefix, RGB in the original change annotation, test foreground pixels.
CLASSES = (
    ("water", (0, 0, 255), 2215031),
    ("ground", (128, 128, 128), 66682931),  # Surface
    ("low_vegetation", (0, 128, 0), 40496140),
    ("tree", (0, 255, 0), 10597413),
    ("building", (128, 0, 0), 53276305),
    ("playground", (255, 0, 0), 1120571),
)
LAYOUTS = (
    ("T1", "T2", "GT_T1_COLORED", "GT_T2_COLORED"),
    ("im1", "im2", "label1", "label2"),
)
# A single lookup per pixel. 0 = unchanged, 255 = unknown color.
LUT = np.full(1 << 24, 255, dtype=np.uint8)
LUT[0xffffff] = 0
for index, (_, (r, g, b), _) in enumerate(CLASSES, 1):
    LUT[(r << 16) + (g << 8) + b] = index


def decode(path):
    with Image.open(path) as image:
        if image.size != (512, 512) or image.mode not in ("P", "RGB", "RGBA"):
            raise ValueError(f"{path}: expected a 512 x 512 color annotation")
        pixels = np.asarray(image.convert("RGB"))
    key = pixels[:, :, 0].astype(np.uint32)
    key = (key << 8) + pixels[:, :, 1]
    key = (key << 8) + pixels[:, :, 2]
    codes = LUT[key]
    if codes.max() == 255:
        color = pixels[codes == 255][0].tolist()
        raise ValueError(f"{path}: unexpected RGB {color}")
    return codes


def masks(first, second):
    # An annotated building -> building change also counts. Never filter by a != b.
    for i, (name, _, _) in enumerate(CLASSES, 1):
        yield name, ((first == i) | (second == i)).astype(np.uint8)


def find_split(root):
    for layout in LAYOUTS:
        paths = [root / folder for folder in layout]
        if all(path.is_dir() for path in paths):
            break
    else:
        raise ValueError(f"Expected one of {LAYOUTS} under {root}")
    groups = [{f.name for f in path.iterdir() if f.is_file() and f.suffix == ".png"}
              for path in paths]
    if len(groups[0]) != 1694 or any(group != groups[0] for group in groups[1:]):
        raise ValueError("Expected 1694 matching .png filenames in all four directories")
    return paths, sorted(groups[0])


def convert(paths, names, dest=None, copy_images=False):
    totals = {name: 0 for name, _, _ in CLASSES}
    if dest is not None:
        for name in totals:
            (dest / f"{name}_label_cvt").mkdir()
    for number, filename in enumerate(names, 1):
        first, second = (decode(path / filename) for path in paths[2:])
        for name, mask in masks(first, second):
            totals[name] += int(mask.sum())
            if dest is not None:
                Image.fromarray(mask).save(dest / f"{name}_label_cvt" / filename)
        if number % 100 == 0:
            print(f"Checked {number}/{len(names)} pairs", flush=True)
    print("Positive pixels", totals)
    if totals != {name: count for name, _, count in CLASSES}:
        raise ValueError("Foreground totals differ from the reference SECOND test set")
    if dest is not None:
        for src, folder in zip(paths[:2], ("im1", "im2")):
            if copy_images:
                (dest / folder).mkdir()
                for filename in names:
                    shutil.copyfile(src / filename, dest / folder / filename)
            else:
                (dest / folder).symlink_to(src.resolve(), target_is_directory=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Raw test directory")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="New directory for evaluation")
    mode.add_argument("--check-only", action="store_true", help="No output files")
    parser.add_argument("--copy-images", action="store_true", help="Copy instead of linking")
    args = parser.parse_args()
    source = args.source.resolve()
    paths, names = find_split(source)
    if args.check_only:
        convert(paths, names)
    else:
        dest = args.output.absolute()
        if dest.exists() or dest.is_symlink():
            parser.error("Choose a new output directory")
        if any(path.resolve() in dest.resolve().parents for path in paths):
            parser.error("Keep the output outside the four input folders")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
            result = Path(staging) / "converted"
            result.mkdir()
            convert(paths, names, result, args.copy_images)
            result.rename(dest)
        print("Prepared", dest)
    print("SECOND_OK", len(names), "pairs, 6 queries")


if __name__ == "__main__":
    main()
