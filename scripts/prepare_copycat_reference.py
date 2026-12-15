"""Download the reference images (R) of CopyCat characters from the CopyCat dataset on the Hugging
Face Hub (copycat-project/copycat, validation split).

    python scripts/prepare_copycat_reference.py --list
    python scripts/prepare_copycat_reference.py hulk squirtle      # -> data/references/copycat/<name>/
    python scripts/prepare_copycat_reference.py --all

data/copycat50/references.json lists five image ids of each character with the hash of the decoded
image, which is checked. The images are not distributed here.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATASET = "copycat-project/copycat"


def decode(jpeg_base64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(jpeg_base64))).convert("RGB")


def digest(image: Image.Image) -> str:
    return hashlib.sha256(image.tobytes() + str(image.size).encode()).hexdigest()


def load_rows(ids: set[str]) -> dict[str, str]:
    """image_id -> base64 JPEG."""
    from datasets import load_dataset

    ds = load_dataset(DATASET, split="validation").select_columns(["image_id", "jpeg_base64"])
    return {r["image_id"]: r["jpeg_base64"] for r in ds if r["image_id"] in ids}


def write(refs: dict, names: list[str], rows: dict[str, str], out: Path) -> None:
    for name in names:
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        files = {}
        for i, item in enumerate(refs[name]):
            if item["image_id"] not in rows:
                raise SystemExit(f"{name}: image {item['image_id']} is not in the dataset any more")
            image = decode(rows[item["image_id"]])
            if digest(image) != item["sha256"]:
                print(f"{name}: image {item['image_id']} differs from the one used in the paper "
                      "(changed in the dataset, or decoded by another JPEG library)")
            files[f"{i:02d}_{item['image_id']}.png"] = image   # sorted by name = the order of R
        extra = [p.name for p in d.iterdir() if p.name not in files]
        if extra:
            raise SystemExit(f"{d} holds other files ({extra[0]}); remove them first")
        for fname, image in files.items():
            image.save(d / fname)
        print(f"{name}: {len(files)} images -> {d}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="characters (see --list)")
    ap.add_argument("--all", action="store_true", help="all 50 characters")
    ap.add_argument("--list", action="store_true", help="print the character names")
    ap.add_argument("--out", type=Path, default=ROOT / "data/references/copycat")
    a = ap.parse_args(argv)
    refs = json.loads((ROOT / "data/copycat50/references.json").read_text(encoding="utf-8"))
    if a.list:
        print("\n".join(sorted(refs)))
        return 0
    names = sorted(refs) if a.all else a.names
    unknown = [n for n in names if n not in refs]
    if unknown or not names:
        ap.error(f"unknown characters {unknown}" if unknown else "give characters, --all or --list")
    rows = load_rows({it["image_id"] for n in names for it in refs[n]})
    write(refs, names, rows, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
