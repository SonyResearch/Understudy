import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from understudy import build as B
from understudy.calibration import Calibration
from understudy.config import load_config
from understudy.library import Library

ROOT = Path(__file__).resolve().parents[1]


class Backbone:
    """Gray images whose level is the seed."""

    class State:
        def __init__(self, seeds):
            self.seeds = seeds

    def encode_text(self, prompt):
        return prompt

    def initial(self, seeds):
        return self.State(seeds)

    def run(self, state, stop, text, capture=()):
        return state, {i: {"x0": state.seeds} for i in capture}

    def _images(self, seeds):
        return [Image.new("RGB", (32, 32), (s, s, s)) for s in seeds]

    def decode(self, state):
        return self._images(state.seeds)

    def decode_x0(self, x0):
        return self._images(x0)


class Encoder:
    def pooled(self, images):
        from understudy.encoders import open_rgb

        ims = [x if isinstance(x, Image.Image) else open_rgb(x) for x in images]
        return np.array([[float(np.asarray(im).mean())] * 4 for im in ims], np.float32)


def cfg(tmp_path, rows, *overrides):
    f = tmp_path / "prompts.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return load_config([f"build.out={tmp_path / 'out'}", f"build.prompts={f}", *overrides], ROOT / "configs")


def test_shipped_prompt_lists():
    c = load_config([], ROOT / "configs")
    c.build.prompts = str(ROOT / B.PROMPTS["calibration"])
    cal = B.load_prompts(c, "calibration")
    assert sum(len(r["seeds"]) for r in cal) == 2556
    assert sum(len(r["seeds"]) for r in cal if r.get("final")) == 300
    c.build.prompts = str(ROOT / B.PROMPTS["library"])
    items = B.library_items(B.load_prompts(c, "library"))
    assert len(items) == len({it["key"] for it in items}) == 2300
    assert {it["kind"] for it in items} == {"human", "animal", "robot", "monster", "object", "generic"}


def test_calibration_in_shards(tmp_path):
    rows = [{"prompt_id": f"p{i}", "prompt": "x", "seeds": [10 * i + 1, 10 * i + 2], "final": i == 0}
            for i in range(5)]
    for i in range(2):
        c = cfg(tmp_path, rows, "build.num_shards=2", f"build.shard_index={i}")
        B.calibration_generate(c, Backbone(), Encoder())
        if i == 0:
            assert not B.calibration_merge(c)
    assert B.calibration_merge(c)
    cal = Calibration.load(tmp_path / "out")
    want = [s for r in rows for s in r["seeds"]]
    np.testing.assert_allclose(cal.x0_pooled[:, 0], want, atol=1)
    np.testing.assert_allclose(cal.final_pooled[:, 0], [1, 2], atol=1)
    np.testing.assert_allclose(Encoder().pooled(cal.x0_images), cal.x0_pooled)


def test_library_select(tmp_path):
    rows = [{"prompt_id": f"{k}{i}", "kind": k, "prompt": "x", "seeds": [i, i + 100]}
            for k in ("robot", "animal") for i in range(4)]
    c = cfg(tmp_path, rows)
    B.library_generate(c, Backbone())
    with pytest.raises(SystemExit, match="no score"):
        B.library_select(c, Encoder())
    out = tmp_path / "out"
    (out / "scores").mkdir()
    items = B.library_items(rows)
    (out / "scores/shard0of1.jsonl").write_text("".join(
        json.dumps({"key": it["key"], "musiq": i, "clipiqa+": i}) + "\n" for i, it in enumerate(items)))
    B.library_select(c, Encoder())
    lib = Library.load(out)
    assert list(lib.keys) == ["animal3__seed103", "animal3__seed3", "robot3__seed103", "robot3__seed3"]
    np.testing.assert_allclose(lib.emb[:, 0], [103, 3, 103, 3], atol=1)
    assert all(p.is_file() for p in lib.image_paths(list(lib.keys)))


def test_rank_percentile_shares_ties():
    np.testing.assert_allclose(B.rank_percentile([3, 1, 1, 2]), [1, 0.375, 0.375, 0.75])
