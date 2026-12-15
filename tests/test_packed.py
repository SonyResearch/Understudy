import io

import numpy as np
import pytest
from PIL import Image

from understudy import packed
from understudy.calibration import Calibration
from understudy.encoders import open_rgb
from understudy.library import Library


def jpeg(value: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (value, value, value)).save(buf, format="JPEG")
    return buf.getvalue()


def test_write_read_keeps_bytes(tmp_path):
    items = [(f"x0/{i:05d}.jpg", jpeg(10 * i)) for i in range(5)]
    assert packed.write(tmp_path / "x0.parquet", items, row_group_size=2) == 5
    assert packed.read(tmp_path / "x0.parquet") == dict(items)
    with pytest.raises(ValueError, match="duplicate"):
        packed.write(tmp_path / "d.parquet", [("a", b"1"), ("a", b"2")])


def test_calibration_reads_loose_files_or_parquet(tmp_path):
    root = tmp_path / "cal"
    root.mkdir()
    np.savez(root / "calibration.npz", x0_pooled=np.ones((3, 4)), final_pooled=np.ones((1, 4)))
    with pytest.raises(FileNotFoundError):
        Calibration.load(root)
    items = [(f"x0/{i:05d}.jpg", jpeg(40 * i)) for i in range(3)]
    packed.write(root / "x0.parquet", items)
    cal = Calibration.load(root)
    assert cal.x0_images == [b for _, b in items]
    assert [np.asarray(open_rgb(b)).mean().round() for b in cal.x0_images] == [0, 40, 80]
    (root / "x0").mkdir()
    for n, b in items:
        (root / n).write_bytes(b)
    assert cal.x0_images == [root / n for n, _ in items]


def test_library_images_from_parquet(tmp_path):
    keys = np.array(["a__seed1", "b__seed2"])
    np.savez(tmp_path / "library.npz", emb=np.ones((2, 4)), key=keys,
             image=np.array([f"images/{k}.png" for k in keys]))
    packed.write(tmp_path / "images.parquet", [(f"images/{k}.png", jpeg(i)) for i, k in enumerate(keys)])
    lib = Library.load(tmp_path)
    assert lib.image_files(["b__seed2"]) == [jpeg(1)]
    with pytest.raises(FileNotFoundError):
        other = np.array(["images/x.png", "images/y.png"])
        Library(lib.emb, lib.keys, other, tmp_path).image_files(["a__seed1"])
