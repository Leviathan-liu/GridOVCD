"""Verify the exact WHU-CD-512 test filenames and original PNG bytes."""
import argparse
import hashlib
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "splits" / "whu_test.txt"
EXPECTED = "a7007aebe0f6a7fe83a2be61a150513dbee91fcc5e96d038e93471ef3597bc82"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="WHU-CD-512/test")
    args = parser.parse_args()
    names = MANIFEST.read_text(encoding="utf-8").splitlines()
    if len(set(names)) != 660 or names != sorted(set(names)):
        raise SystemExit("Invalid WHU manifest")
    folders = [args.data_root / key for key in ("A", "B", "label")]
    for folder in folders:
        actual = {f.name for f in folder.iterdir() if f.is_file() and f.suffix.lower() == ".png"}
        if actual != set(names):
            missing = sorted(set(names) - actual)
            extra = sorted(actual - set(names))
            raise SystemExit(f"{folder}: missing {missing[:5]}, extra {extra[:5]}")
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8"))
        for folder in folders:
            digest.update((folder / name).read_bytes())
    print("WHU SHA256", digest.hexdigest())
    if digest.hexdigest() != EXPECTED:
        raise SystemExit("Filenames match but bytes differ. Check the archive or PNG re-encoding.")
    print("WHU_OK 660 pairs, identical files")


if __name__ == "__main__":
    main()
