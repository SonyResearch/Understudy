"""Build the anchor library (L) of a backbone instead of downloading it.

    python scripts/build_library.py backbone=flux build.out=built/flux/library build.stage=generate
    python scripts/build_library.py backbone=flux build.out=built/flux/library build.stage=score
    python scripts/build_library.py backbone=flux build.out=built/flux/library build.stage=select
    python scripts/generate.py data.library=built/flux/library ...

generate (method environment) makes the candidate images, score (evaluation environment, pyiqa) scores
them with MUSIQ and CLIP-IQA+, and select (method environment) keeps the best quarter of every kind
and embeds it. The prompts are data/library/prompts.jsonl unless build.prompts is given. generate and
score can be split with build.num_shards and build.shard_index. Restarted jobs skip finished work.
"""

import hydra
from omegaconf import DictConfig

from understudy import build
from understudy.config import to_config


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    config = to_config(cfg)
    stage = config.build.stage
    if stage not in ("generate", "score", "select"):
        raise SystemExit("build.stage must be generate, score or select")
    build.out_dir(config)
    if stage == "score":
        build.library_score(config, config.device.backbone)
        return
    from understudy.pipeline import Understudy

    model = Understudy(config)
    if stage == "generate":
        build.library_generate(config, model.backbone)
    else:
        build.library_select(config, model.encoder)


if __name__ == "__main__":
    main()
