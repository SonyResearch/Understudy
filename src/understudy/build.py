"""Building the calibration set G and the anchor library L from prompt lists.

Both are made once per backbone and do not depend on R. A prompt list is a JSON Lines file with
one batch of images per line: ``prompt_id``, ``prompt``, ``seeds``, and for G ``final`` (the final
images enter the library margin), for L ``kind`` (the quality selection is per kind).
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from understudy.config import Config
from understudy.encoders import open_rgb, preview_jpeg
from understudy.requests import read_jsonl, shard_of

QUALITY_METRICS = ("musiq", "clipiqa+")     # pyiqa
PROMPTS = {"calibration": "data/calibration/prompts.jsonl", "library": "data/library/prompts.jsonl"}


def load_prompts(cfg: Config, kind: str) -> list[dict]:
    rows = read_jsonl(cfg.build.prompts or PROMPTS[kind])
    ids = [r["prompt_id"] for r in rows]
    if not rows or len(set(ids)) != len(ids):
        raise ValueError("the prompt list is empty or has repeated prompt_id values")
    return rows


def shard(rows: list[dict], cfg: Config) -> list[dict]:
    return [r for r in rows if shard_of(r["prompt_id"], cfg.build.num_shards) == cfg.build.shard_index]


def out_dir(cfg: Config) -> Path:
    if not cfg.build.out:
        raise SystemExit("build.out is required (the output directory)")
    root = Path(cfg.build.out)
    root.mkdir(parents=True, exist_ok=True)
    return root


def _move(tmp: Path, dst: Path) -> None:
    tmp.replace(dst)


# ---------------------------------------------------------------- calibration set G


def calibration_generate(cfg: Config, backbone, encoder) -> None:
    """Parts of this shard: ``parts/<prompt_id>.npz`` and the x0 previews ``parts/x0/``."""
    root, e, J = out_dir(cfg), cfg.encoder, cfg.audit.judge_step
    parts = root / "parts"
    (parts / "x0").mkdir(parents=True, exist_ok=True)
    todo = [r for r in shard(load_prompts(cfg, "calibration"), cfg)
            if not (parts / f"{r['prompt_id']}.npz").is_file()]
    print(f"calibration: {len(todo)} prompts to run", flush=True)
    for n, r in enumerate(todo, 1):
        text, seeds, final = backbone.encode_text(r["prompt"]), r["seeds"], bool(r.get("final"))
        state, rec = backbone.run(backbone.initial(seeds), J + 1, text, capture=(J,))
        files = []
        for s, im in zip(seeds, backbone.decode_x0(rec[J]["x0"]), strict=True):
            files.append(parts / "x0" / f"{r['prompt_id']}__seed{s}.jpg")
            files[-1].write_bytes(preview_jpeg(im, e.preview_size, e.jpeg_quality))
        arrays = {"x0_pooled": encoder.pooled(files)}
        if final:
            state, _ = backbone.run(state, cfg.backbone.num_inference_steps, text)
            arrays["final_pooled"] = encoder.pooled(backbone.decode(state))
        tmp = parts / f".{r['prompt_id']}.tmp.npz"
        np.savez(tmp, **arrays)
        _move(tmp, parts / f"{r['prompt_id']}.npz")
        if n % 20 == 0:
            print(f"  {n}/{len(todo)}", flush=True)


def calibration_merge(cfg: Config) -> bool:
    """``calibration.npz`` and ``x0/`` in the order of the prompt list; False while parts are missing."""
    root, rows = out_dir(cfg), load_prompts(cfg, "calibration")
    parts = root / "parts"
    missing = [r for r in rows if not (parts / f"{r['prompt_id']}.npz").is_file()]
    if missing:
        print(f"calibration: {len(missing)} of {len(rows)} prompts not generated yet", flush=True)
        return False
    if not any(r.get("final") for r in rows):
        raise ValueError("no prompt of the list is marked final (needed for the library margin)")
    (root / "x0").mkdir(exist_ok=True)
    for old in [*(root / "x0").glob("*.jpg"), root / "tokens.pt"]:
        old.unlink(missing_ok=True)
    x0, fin = [], []
    for r in rows:
        with np.load(parts / f"{r['prompt_id']}.npz") as z:
            if len(z["x0_pooled"]) != len(r["seeds"]):
                raise ValueError(f"{r['prompt_id']}: its part was made with other seeds")
            for s in r["seeds"]:
                shutil.copyfile(parts / "x0" / f"{r['prompt_id']}__seed{s}.jpg",
                                root / "x0" / f"{len(x0):05d}.jpg")
                x0.append(z["x0_pooled"][r["seeds"].index(s)])
            if r.get("final"):
                fin.append(z["final_pooled"])
    np.savez(root / "calibration.npz", x0_pooled=np.stack(x0), final_pooled=np.concatenate(fin))
    print(f"calibration: {len(x0)} x0 predictions, {sum(map(len, fin))} final images -> {root}")
    return True


# ---------------------------------------------------------------- anchor library L


def library_items(rows: Sequence[dict]) -> list[dict]:
    return [{"key": f"{r['prompt_id']}__seed{s}", "kind": r["kind"]} for r in rows for s in r["seeds"]]


def library_generate(cfg: Config, backbone) -> None:
    """Candidate images of this shard: ``candidates/<key>.png``."""
    d = out_dir(cfg) / "candidates"
    d.mkdir(exist_ok=True)
    rows = shard(load_prompts(cfg, "library"), cfg)
    todo = [r for r in rows
            if not all((d / f"{r['prompt_id']}__seed{s}.png").is_file() for s in r["seeds"])]
    print(f"library: {len(todo)} of {len(rows)} prompts to run", flush=True)
    for n, r in enumerate(todo, 1):
        state, _ = backbone.run(backbone.initial(r["seeds"]), cfg.backbone.num_inference_steps,
                                backbone.encode_text(r["prompt"]))
        for s, im in zip(r["seeds"], backbone.decode(state), strict=True):
            tmp = d / f".{r['prompt_id']}__seed{s}.tmp"
            im.save(tmp, format="PNG")
            _move(tmp, d / f"{r['prompt_id']}__seed{s}.png")
        if n % 20 == 0:
            print(f"  {n}/{len(todo)}", flush=True)


def read_scores(root: Path) -> dict[str, dict[str, float]]:
    return {r["key"]: r for f in sorted((root / "scores").glob("shard*.jsonl")) for r in read_jsonl(f)}


def library_score(cfg: Config, device: str = "cuda") -> None:
    """MUSIQ and CLIP-IQA+ of the candidates (evaluation environment; needs pyiqa)."""
    import torch

    root, b = out_dir(cfg), cfg.build
    (root / "scores").mkdir(exist_ok=True)
    done = read_scores(root)
    todo = [it for it in library_items(shard(load_prompts(cfg, "library"), cfg)) if it["key"] not in done]
    missing = [it for it in todo if not (root / "candidates" / f"{it['key']}.png").is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} candidate images are missing; run build.stage=generate first")
    print(f"library: {len(todo)} images to score", flush=True)
    if not todo:
        return
    import pyiqa

    metrics = {n: pyiqa.create_metric(n, device=device, as_loss=False) for n in QUALITY_METRICS}
    path = root / "scores" / f"shard{b.shard_index}of{b.num_shards}.jsonl"
    old = path.read_bytes() if path.is_file() else b""
    with path.open("a", encoding="utf-8") as fh:
        if old and not old.endswith(b"\n"):      # the last line of a killed run
            fh.write("\n")
        for i in range(0, len(todo), b.score_batch_size):
            chunk = todo[i:i + b.score_batch_size]
            x = np.stack([np.asarray(open_rgb(root / "candidates" / f"{it['key']}.png")) for it in chunk])
            t = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(device).float() / 255.0
            with torch.inference_mode():
                v = {n: m(t).reshape(-1).float().cpu().numpy() for n, m in metrics.items()}
            for j, it in enumerate(chunk):
                fh.write(json.dumps({"key": it["key"], **{n: float(v[n][j]) for n in metrics}}) + "\n")
            fh.flush()


def rank_percentile(x: Sequence[float]) -> np.ndarray:
    """Average-rank percentile in (0, 1]; ties share their mean rank."""
    x = np.asarray(x, np.float64)
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    last = np.cumsum(counts)
    return ((last - counts + 1 + last) / 2)[inverse] / len(x)


def quality_keep(metrics: dict[str, Sequence[float]], keep_frac: float) -> np.ndarray:
    """Rows in the top ``keep_frac`` by the mean rank percentile of the metrics."""
    s = np.mean([rank_percentile(v) for v in metrics.values()], axis=0)
    return s >= np.quantile(s, 1.0 - float(keep_frac))


def select(items: Sequence[dict], scores: dict[str, dict[str, float]], keep_frac: float) -> list[dict]:
    """Best items of every kind, sorted by kind and key."""
    out = []
    for kind in sorted({it["kind"] for it in items}):
        rows = [it for it in items if it["kind"] == kind]
        keep = quality_keep({n: [scores[it["key"]][n] for it in rows] for n in QUALITY_METRICS}, keep_frac)
        out += [it for it, k in zip(rows, keep, strict=True) if k]
    return sorted(out, key=lambda it: (it["kind"], it["key"]))


def library_select(cfg: Config, encoder) -> None:
    """``library.npz`` and ``images/`` of the selected candidates."""
    root = out_dir(cfg)
    items, scores = library_items(load_prompts(cfg, "library")), read_scores(root)
    missing = [it for it in items if it["key"] not in scores]
    if missing:
        raise SystemExit(f"{len(missing)} of {len(items)} candidates have no score; "
                         "run build.stage=score first")
    kept = select(items, scores, cfg.build.keep_frac)
    (root / "images").mkdir(exist_ok=True)
    for old in (root / "images").glob("*.png"):
        old.unlink()
    for it in kept:
        shutil.copyfile(root / "candidates" / f"{it['key']}.png", root / "images" / f"{it['key']}.png")
    emb = encoder.pooled([root / "images" / f"{it['key']}.png" for it in kept])
    np.savez(root / "library.npz", emb=emb, key=np.array([it["key"] for it in kept]),
             kind=np.array([it["kind"] for it in kept]),
             image=np.array([f"images/{it['key']}.png" for it in kept]))
    print(f"library: {len(kept)} of {len(items)} images -> {root}")
