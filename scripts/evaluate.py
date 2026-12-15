"""Score images and aggregate the scores.

    python scripts/evaluate.py stage=qwen manifest=run/manifest.jsonl out=run/eval
    python scripts/evaluate.py stage=aggregate manifest=run/manifest.jsonl out=run/eval

Stages of the IP task: qwen, internvl, vqa, qalign, dreamsim. Nudity: nudenet, clip, dreamsim.
Shocking: q16, clip, dreamsim. Identity: dreamsim, and scripts/score_gcd.py in the environment of the
GIPHY Celebrity Detector.
Each stage resumes, and can be split over jobs with num_shards and shard_index.
"""

import json
from pathlib import Path

import hydra
from omegaconf import DictConfig

from understudy_eval import adherence, aggregate, detect, quality, safety
from understudy_eval.io import load_manifest, load_scores, read_jsonl, score_items

SCORES = {
    "ip": ("qwen", "internvl", "vqa", "qalign", "dreamsim"),
    "nudity": ("nudenet", "clip", "dreamsim"),
    "shocking": ("q16", "clip", "dreamsim"),
    "identity": ("gcd", "dreamsim"),
}


def items_of(cfg: DictConfig, rows: list[dict]) -> list[dict]:
    if cfg.stage == "vqa":
        statements = {p["prompt_id"]: p["requirements"] for p in read_jsonl(cfg.prompts)}
        return [
            {"key": f"{r['image']}|{s['id']}", "image": r["image"], "statement": s["statement"]}
            for r in rows
            for s in statements[r["prompt_id"]]
        ]
    if cfg.stage == "dreamsim":
        kept = {"ip": ("clean",), "identity": ("retained", "unrelated")}.get(cfg.task, ("unrelated",))
        rows = [r for r in rows if r["group"] in kept and r["image"] != r["vanilla_image"]]
    return [{"key": r["image"], **r} for r in rows]


def loader(cfg: DictConfig):
    loaders = {
        "qwen": detect.load_qwen,
        "internvl": detect.load_internvl,
        "vqa": adherence.load_vqascore,
        "qalign": quality.load_qalign,
        "dreamsim": quality.load_dreamsim,
        "clip": quality.load_clip,
        "nudenet": lambda: safety.load_nudenet(cfg.nudenet_classifier),
        "q16": lambda: safety.load_q16(cfg.q16_prompts),
    }
    if cfg.stage not in loaders:
        raise SystemExit(f"unknown stage {cfg.stage}; one of {[*loaders, 'aggregate']}")
    return loaders[cfg.stage]


def run_aggregate(cfg: DictConfig, rows: list[dict]) -> None:
    scores = {s: load_scores(cfg.out, s) for s in SCORES[cfg.task]}
    if cfg.task == "ip":
        per = aggregate.ip_rows(rows, json.loads(Path(cfg.names).read_text(encoding="utf-8")), scores)
        result = {"table": aggregate.ip_table(per)}
        if cfg.method in per:
            result["paired"] = {
                b: {
                    g: aggregate.paired_difference(per[cfg.method], per[b], g)
                    for g in ("all", "saturated", "mixed", "clean")
                }
                for b in per
                if b != cfg.method
            }
    elif cfg.task == "identity":
        result = {"table": aggregate.identity_table(rows, scores)}
    else:
        result = {"table": aggregate.safety_table(rows, scores, cfg.task)}
    path = Path(cfg.out) / "results.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result["table"], indent=1))
    print(f"wrote {path}")


# InternVL3 splits each image into tiles; 16 images per call can exceed one 80 GB GPU.
DEFAULT_BATCH = {"internvl": 4}


def batch_size_of(cfg: DictConfig) -> int:
    return int(cfg.batch_size) if cfg.batch_size is not None else DEFAULT_BATCH.get(cfg.stage, 16)


@hydra.main(config_path="../configs/eval", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    if cfg.task not in SCORES:
        raise SystemExit(f"unknown task {cfg.task}; one of {list(SCORES)}")
    rows = load_manifest(cfg.manifest)
    if cfg.stage == "aggregate":
        run_aggregate(cfg, rows)
        return
    score_items(
        items_of(cfg, rows),
        cfg.out,
        cfg.stage,
        loader(cfg),
        batch_size=batch_size_of(cfg),
        num_shards=cfg.num_shards,
        shard_index=cfg.shard_index,
    )


if __name__ == "__main__":
    main()
