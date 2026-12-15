"""Images packed into one Parquet file.

The released calibration sets and libraries (``hub.py``) keep their images in Parquet files
instead of thousands of small files, which would exceed the request limits of the Hugging Face
Hub on download. A file has one row per image: ``name``, the path the image would have relative
to the directory (``x0/00000.jpg``, ``images/<key>.png``), and ``image``, the encoded file bytes,
unchanged. Locally built directories keep the loose files; the loaders read either.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path


def write(path: str | Path, items: Iterable[tuple[str, bytes]], row_group_size: int = 256) -> int:
    """Write (name, bytes) pairs; returns the number of rows."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    names, data = [], []
    for name, b in items:
        names.append(str(name))
        data.append(bytes(b))
    if len(set(names)) != len(names):
        raise ValueError("duplicate image names")
    table = pa.table({"name": pa.array(names, pa.string()), "image": pa.array(data, pa.binary())})
    pq.write_table(table, path, compression="none", row_group_size=row_group_size)
    return len(names)


def read(path: str | Path) -> dict[str, bytes]:
    """name -> encoded bytes of every image in the file."""
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=["name", "image"])
    return dict(zip(t.column("name").to_pylist(), t.column("image").to_pylist(), strict=True))


def resolve(root: Path, packed: str, names: list[str]) -> list[Path | bytes]:
    """The images ``names`` (relative to ``root``): loose files when they all exist, else the
    bytes from ``root / packed``."""
    paths = [root / n for n in names]
    if all(p.is_file() for p in paths):
        return paths
    if not (root / packed).is_file():
        missing = sum(not p.is_file() for p in paths)
        raise FileNotFoundError(f"{missing} images missing in {root} and no {packed}")
    data = read(root / packed)
    missing = [n for n in names if n not in data]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing in {root / packed}, e.g. {missing[0]}")
    return [data[n] for n in names]
