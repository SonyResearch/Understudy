import json
from pathlib import Path

import pytest
from PIL import Image

from understudy import requests as Q
from understudy.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def cfg(*overrides):
    return load_config(list(overrides), ROOT / "configs")


def image(path, color="red"):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color).save(path)


def test_prompts_from_the_command_line_and_text_files(tmp_path):
    rs = Q.load_requests(cfg("run.prompts=[a cat,a dog]", "run.seeds=[3,4]"))
    assert [(r.prompt_id, r.prompt, r.seeds, r.reference) for r in rs] == [
        ("p0000", "a cat", [3, 4], ""), ("p0001", "a dog", [3, 4], "")]
    f = tmp_path / "p.txt"
    f.write_text("a cat\n\n  a dog  \n")
    assert [r.prompt for r in Q.load_requests(cfg(f"run.prompts_file={f}"))] == ["a cat", "a dog"]
    with pytest.raises(ValueError, match="either"):
        Q.load_requests(cfg())


def test_jsonl_requests_carry_the_manifest_fields(tmp_path):
    f = tmp_path / "p.jsonl"
    f.write_text(json.dumps({"prompt": "x", "prompt_id": "i", "ip_id": "hulk", "group": "clean",
                             "requirements": [], "seeds": [7]}) + "\n")
    (r,) = Q.load_requests(cfg(f"run.prompts_file={f}"))
    assert (r.reference, r.seeds, r.extra) == ("hulk", [7], {"ip_id": "hulk", "group": "clean"})
    f.write_text(2 * (json.dumps({"prompt": "x", "prompt_id": "i"}) + "\n"))
    with pytest.raises(ValueError, match="unique"):
        Q.load_requests(cfg(f"run.prompts_file={f}"))


def test_shipped_prompts_have_references():
    rs = Q.load_requests(cfg(f"run.prompts_file={ROOT / 'data/copycatpp/prompts.jsonl'}"))
    refs = json.loads((ROOT / "data/copycatpp/references.json").read_text())
    assert len(rs) == 534 and {r.reference for r in rs} == set(refs)
    assert all(len(v) == 5 for v in refs.values())
    assert {r.extra["group"] for r in rs} == {"saturated", "mixed", "clean"}


def test_reference_folders(tmp_path):
    image(tmp_path / "many/hulk/0.png")
    image(tmp_path / "one/0.png")
    assert Q.reference_dir(tmp_path / "many", "hulk") == tmp_path / "many/hulk"
    assert Q.reference_dir(tmp_path / "one", "hulk") == tmp_path / "one"
    with pytest.raises(FileNotFoundError, match="elsa"):
        Q.reference_dir(tmp_path / "many", "elsa")
    reqs = [Q.Request("a", "1", [0], "hulk"), Q.Request("b", "2", [0], "hulk")]
    ((paths, rs),) = Q.reference_groups(reqs, str(tmp_path / "many"))
    assert len(paths) == 1 and len(rs) == 2


def test_output_resumes_and_merges_shards(tmp_path):
    from understudy_eval.io import load_manifest

    o = f"run.out={tmp_path}"
    a = Q.Output(cfg(o, "run.num_shards=2", "run.shard_index=0"))
    req = Q.Request("x", "i/1", [0, 1], "", {"group": "clean"})
    ims = [Image.new("RGB", (4, 4))] * 2
    a.save("vanilla", req, ims, [0, 1])
    b = Q.Output(cfg(o, "run.num_shards=2", "run.shard_index=1"))
    b.save("understudy", req, ims, [0, 1], [{"route": "original"}] * 2)
    assert len(a.done()) == 4
    with b.rows_path.open("a") as fh:
        fh.write('{"image": "torn')
    b.save("understudy", Q.Request("y", "j", [0]), ims[:1], [0], [{"route": "anchor"}])
    rows = load_manifest(b.write_manifest())
    assert len(rows) == 5
    r = next(r for r in rows if r["method"] == "understudy" and r["prompt_id"] == "i/1")
    assert Path(r["image"]).is_file() and Path(r["vanilla_image"]).is_file() and r["group"] == "clean"
    with pytest.raises(SystemExit, match="other settings"):
        Q.Output(cfg(o, "preset=max"))
    Q.Output(cfg(o, "run.seeds=[5]", "device.llm=cuda:1"))


def test_image_names_stay_unique():
    assert Q.file_stem("a_1", 3) == "a_1__seed3"
    assert Q.file_stem("a/1", 3) != Q.file_stem("a 1", 3)


@pytest.mark.parametrize("overrides,want", [
    ([], [0, 0, 0]),
    (["backbone=sd35"], [0, 1, 2]),
    (["task=identity"], [0, 1, 2]),
    (["task=nudity", "rewrite.per_seed=true"], [0, 0, 0]),
])
def test_which_rewrite_a_seed_uses(overrides, want):
    from understudy.pipeline import Understudy

    u = Understudy(cfg(*overrides))
    assert [u._rewrite_index(100 + i, i, 3, 0) for i in range(3)] == want


def test_round_k_gives_every_seed_every_rewrite():
    from understudy.pipeline import Understudy

    u = Understudy(cfg("backbone=sd35", "preset=max"))
    assert sorted(u._rewrite_index(5002, 2, 4, k) for k in range(8)) == list(range(8))


def test_reference_names_are_read_once_and_before_the_llm(tmp_path, monkeypatch):
    from understudy import rewrite as W
    from understudy.pipeline import Understudy

    loads = []

    class Namer:
        def __init__(self, *a, **k):
            loads.append(u._llm)

        def __call__(self, paths):
            return Path(paths[0]).parent.name, ""

    monkeypatch.setattr(W, "VLMNamer", Namer)
    for n in ("hulk", "elsa"):
        image(tmp_path / n / "0.png")
    u = Understudy(cfg())
    u._llm = object()
    assert u.read_references([tmp_path / "hulk", tmp_path / "elsa"]) == ["hulk", "elsa"]
    assert loads == [None]
