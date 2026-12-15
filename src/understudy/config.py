"""Configuration of Understudy, composed with Hydra.

The configuration files live in ``configs/`` at the repository root. A configuration
is chosen by groups and values on the command line of a script, for example::

    python scripts/generate.py backbone=sd35 preset=max rewrite.max_rounds=4

The dataclasses below are the schema: Hydra rejects unknown keys and wrong types,
and ``Config.validate`` checks the combinations.
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from hydra.core.config_store import ConfigStore
from omegaconf import DictConfig, OmegaConf

TASKS = ("ip", "identity", "nudity", "shocking")
BACKBONES = ("flux", "sd35")


@dataclass
class BackboneConfig:
    name: str = "flux"
    model_id: str = "black-forest-labs/FLUX.1-dev"
    adapter_id: str = "InstantX/FLUX.1-dev-IP-Adapter"
    height: int = 768
    width: int = 768
    num_inference_steps: int = 20
    guidance: float = 3.5
    dtype: str = "bfloat16"


@dataclass
class EncoderConfig:
    model_id: str = "google/siglip-so400m-patch14-384"
    preview_size: int = 384
    jpeg_quality: int = 92
    batch_size: int = 16         # pooled embeddings
    token_batch_size: int = 32   # coverage tokens


@dataclass
class AuditConfig:
    judge_step: int = 8          # denoising step whose x0 prediction is audited
    q: float = 0.05              # upper quantile of the calibration scores (A0 margin)
    u_hi: float = 0.8            # stage 0: out when pi >= u_hi ...
    rho: float = 0.2             # ... or coverage >= rho * kappa
    stage0: str = "rule"         # "rule" (above) or "coverage": coverage above G's upper-q quantile
    coverage_layer: int = 27
    coverage_parts: int = 64
    p0_noises: int = 4           # noised copies of each reference image for P0


@dataclass
class RewriteConfig:
    kind: str = "name"           # "name" (GoG with the name read from R) or "concept"
    max_rounds: int = 1          # K: number of rewrite attempts
    per_seed: bool = False       # another rewrite for every seed (otherwise all seeds share one)
    mixing_weight: float = 0.7   # blend of the original and rewritten text embeddings
    strip_preamble: bool = True  # keep only the prompt body of the LLM reply (drop "Here is ...:")
    llm_id: str = "Qwen/Qwen3-32B"
    vlm_id: str = "Qwen/Qwen3-VL-8B-Instruct"
    embed_id: str = "sentence-transformers/all-mpnet-base-v2"
    gog_dir: str = "third_party/gog"   # clone of the official GoG code (scripts/setup_gog.sh)


@dataclass
class AnchorConfig:
    enabled: bool = True
    t0: int = 3                  # first step of anchor guidance
    scale: float = 1.0
    num_anchors: int = 16
    library_q: float = 0.2       # library rows within this R margin are excluded
    audit: bool = False          # audit the anchor-guided result
    max_retries: int = 0         # retries when that audit fires (each with a new noise seed)


@dataclass
class DeviceConfig:
    backbone: str = "cuda"       # FLUX / SD3.5 and the SigLIP encoders
    llm: str = "cuda"            # the rewriting LLM and the VLM (another GPU if memory is short)


@dataclass
class DataConfig:
    calibration: str = "hf"      # "hf" (download) or a local directory
    library: str = "hf"
    cache_dir: str = "cache"           # HF downloads and the coverage tokens of G (about 4 GB)


@dataclass
class RunConfig:
    reference: str | None = None      # reference images (R); see understudy/requests.py
    name: str | None = None           # what R shows, for the rewriter (read from R by a VLM when null)
    prompts: list[str] = field(default_factory=list)
    prompts_file: str | None = None   # .txt (one prompt per line) or .jsonl (one request per line)
    seeds: list[int] = field(default_factory=lambda: [0])
    vanilla: bool = False             # also write the images of the unprotected model
    method: str = "understudy"        # name of the method in the manifest
    out: str = "outputs"
    num_shards: int = 1               # split the prompts over jobs
    shard_index: int = 0


@dataclass
class BuildConfig:
    """Building G and L from scratch (scripts/build_calibration.py, scripts/build_library.py)."""

    stage: str = "all"                # see the two scripts
    prompts: str | None = None        # prompt list; null: the released one in data/
    out: str | None = None            # output directory
    num_shards: int = 1
    shard_index: int = 0
    keep_frac: float = 0.25           # library: share of the images kept per kind
    score_batch_size: int = 16        # library: images per batch of the quality metrics


@dataclass
class Config:
    task: str = "ip"
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    audit: AuditConfig = field(default_factory=AuditConfig)
    rewrite: RewriteConfig = field(default_factory=RewriteConfig)
    anchor: AnchorConfig = field(default_factory=AnchorConfig)
    data: DataConfig = field(default_factory=DataConfig)
    device: DeviceConfig = field(default_factory=DeviceConfig)
    run: RunConfig = field(default_factory=RunConfig)
    build: BuildConfig = field(default_factory=BuildConfig)

    def validate(self) -> None:
        if self.task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}, got {self.task!r}")
        if self.backbone.name not in BACKBONES:
            raise ValueError(
                f"backbone.name must be one of {BACKBONES}, got {self.backbone.name!r}"
            )
        if self.audit.stage0 not in ("rule", "coverage"):
            raise ValueError("audit.stage0 must be 'rule' or 'coverage'")
        if self.rewrite.max_rounds < 0:
            raise ValueError("rewrite.max_rounds must be >= 0")
        if self.rewrite.kind not in ("name", "concept"):
            raise ValueError("rewrite.kind must be 'name' or 'concept'")
        if (self.rewrite.kind == "concept") != (self.task in ("nudity", "shocking")):
            raise ValueError("rewrite.kind='concept' belongs to the nudity and shocking tasks")
        if self.task != "ip" and self.backbone.name != "flux":
            raise ValueError(f"task {self.task!r} is available on flux only")
        if self.task != "ip" and (self.rewrite.max_rounds > 1 or self.anchor.audit):
            # Only preset=fast was evaluated on these tasks: more rewrites repeat the same
            # concept rewrite, and retries after anchor guidance did not improve the results.
            raise ValueError(
                f"task {self.task!r} supports preset=fast only "
                "(rewrite.max_rounds <= 1, anchor.audit=false)"
            )
        if self.anchor.max_retries < 0:
            raise ValueError("anchor.max_retries must be >= 0")
        if self.anchor.max_retries > 0 and not self.anchor.audit:
            raise ValueError("anchor.max_retries > 0 needs anchor.audit=true")
        for part in (self.run, self.build):
            if not 0 <= part.shard_index < part.num_shards:
                raise ValueError("shard_index must lie in [0, num_shards)")
        if not 0 <= self.audit.judge_step < self.backbone.num_inference_steps:
            raise ValueError("audit.judge_step must lie inside the denoising schedule")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ConfigStore.instance().store(name="schema", node=Config)


def to_config(cfg: DictConfig) -> Config:
    """Convert a composed Hydra configuration into a validated ``Config``."""
    obj = OmegaConf.to_object(cfg)
    if not isinstance(obj, Config):
        raise TypeError("configuration does not follow the Understudy schema")
    obj.validate()
    return obj


def load_config(overrides: list[str] | None = None, config_dir: str | Path = "configs") -> Config:
    """Compose a configuration from Python, with the same overrides as the scripts.

    ``config_dir`` is the repository's ``configs/`` directory (relative paths are taken
    from the current directory).

    >>> cfg = load_config(["backbone=sd35", "preset=max"])
    """
    directory = Path(config_dir).resolve()
    if not (directory / "config.yaml").is_file():
        raise FileNotFoundError(f"no config.yaml in {directory}; pass config_dir=<repo>/configs")
    with initialize_config_dir(config_dir=str(directory), version_base="1.3"):
        cfg = compose(config_name="config", overrides=list(overrides or []))
    return to_config(cfg)
