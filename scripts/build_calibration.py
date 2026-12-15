"""Build the calibration set (G) of a backbone instead of downloading it.

    python scripts/build_calibration.py backbone=flux build.out=built/flux/calibration
    python scripts/generate.py data.calibration=built/flux/calibration ...

The prompts are data/calibration/prompts.jsonl (PartiPrompts) unless build.prompts is given. To split
the work, run build.stage=generate in several jobs with build.num_shards and build.shard_index, then
build.stage=merge once (no GPU). Restarted jobs skip finished prompts.
"""

import hydra
from omegaconf import DictConfig

from understudy import build
from understudy.config import to_config
from understudy.pipeline import Understudy


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    config = to_config(cfg)
    stage = config.build.stage
    if stage not in ("all", "generate", "merge"):
        raise SystemExit("build.stage must be all, generate or merge")
    if stage == "all" and config.build.num_shards > 1:
        raise SystemExit("with several shards, run build.stage=generate and then build.stage=merge")
    build.out_dir(config)
    if stage != "merge":
        model = Understudy(config)
        build.calibration_generate(config, model.backbone, model.encoder)
    if stage != "generate" and not build.calibration_merge(config):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
