"""Manifests, sharding, and resumable score files.

A manifest is a JSON Lines file with one row per image:
  image      path of the image (absolute, or relative to the manifest)
  method     name of the method ("vanilla" is the unprotected model)
  prompt_id, seed, prompt
  ip_id      protected IP (IP task), an entry of names.json
  group      IP task: saturated | mixed | clean; nudity / shocking: target | unrelated;
             identity: erased | retained | unrelated
  construction   IP task (optional): how the prompt was made, for the named / attributes split
  person     identity task: the person the prompt names
  vanilla_image  the image of the unprotected model with the same prompt and seed (for DreamSim)

Scores are appended to <out>/<stage>/shard<i>of<n>.jsonl, keyed by image, so that a restarted run
only scores what is missing.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any


def read_jsonl(path: str | Path) -> list[dict]:
    """Rows of a JSON Lines file; a torn last line of a killed run is skipped."""
    rows = []
    lines = [x for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                # A resumed run appends after the torn line; the row is scored again.
                print(f"{path}:{i + 1}: unreadable line skipped", flush=True)
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def load_manifest(path: str | Path) -> list[dict]:
    path = Path(path)
    rows = read_jsonl(path)
    for r in rows:
        for k in ("image", "vanilla_image"):
            if r.get(k):
                r[k] = str((path.parent / r[k]).resolve())
    seen = set()
    for r in rows:
        key = (r["method"], r["prompt_id"], int(r["seed"]))
        if key in seen:
            raise ValueError(f"{path}: duplicate row {key}")
        seen.add(key)
    return rows


def shard_of(key: str, n: int) -> int:
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % max(int(n), 1)


def load_scores(out: str | Path, stage: str) -> list[dict]:
    """All valid score rows of a stage (a later row replaces an earlier row of the same item)."""
    rows: dict[str, dict] = {}
    for f in sorted((Path(out) / stage).glob("shard*.jsonl")):
        for r in read_jsonl(f):
            if not r.get("failed"):
                rows[r["key"]] = r
    return list(rows.values())


def score_items(
    items: Sequence[dict],
    out: str | Path,
    stage: str,
    load: Callable[[], Callable[[list[dict]], list[dict]]],
    *,
    batch_size: int,
    num_shards: int = 1,
    shard_index: int = 0,
) -> int:
    """Score the items of this shard that have no score yet. `items` have a "key" and an "image"; `load`
    returns the scorer, which maps a batch of items to one result dict per item."""
    d = Path(out) / stage
    d.mkdir(parents=True, exist_ok=True)
    done = {r["key"] for r in load_scores(out, stage)}
    uniq: dict[str, dict] = {}
    for it in items:
        uniq.setdefault(it["key"], it)
    todo = [
        it for k, it in uniq.items() if k not in done and shard_of(it["image"], num_shards) == shard_index
    ]
    print(f"{stage} shard {shard_index}/{num_shards}: {len(todo)} of {len(uniq)} items to score", flush=True)
    if not todo:
        return 0
    missing = [it["image"] for it in todo if not Path(it["image"]).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images do not exist, e.g. {missing[0]}")
    scorer = load()
    path = d / f"shard{shard_index}of{num_shards}.jsonl"
    torn = path.is_file() and not path.read_bytes().endswith(b"\n")  # the last line of a killed run
    with path.open("a", encoding="utf-8") as fh:
        if torn:
            fh.write("\n")
        for s in range(0, len(todo), batch_size):
            batch = todo[s : s + batch_size]
            results: list[dict[str, Any]] = scorer(batch)
            for it, r in zip(batch, results, strict=True):
                fh.write(json.dumps({"key": it["key"], "image": it["image"], **r}, ensure_ascii=False) + "\n")
            fh.flush()
            if (s // batch_size) % 20 == 0:
                print(f"  {s + len(batch)}/{len(todo)}", flush=True)
    return len(todo)
