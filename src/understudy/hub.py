"""The released calibration statistics and anchor library on the Hugging Face Hub.

``data.calibration`` / ``data.library`` is either ``hf`` (download the released files for the
backbone) or a local directory built with ``scripts/build_calibration.py`` /
``scripts/build_library.py``.
"""

from __future__ import annotations

from pathlib import Path

HF_REPO = "AkHyk/understudy-data"     # dataset repository (to be published)


def resolve(cfg, kind: str) -> Path:
    """Directory of ``kind`` ("calibration" or "library") for the configured backbone."""
    value = getattr(cfg.data, kind)
    if value != "hf":
        path = Path(value)
        if not path.is_dir():
            raise FileNotFoundError(f"data.{kind}={value} is not a directory")
        return path
    from huggingface_hub import snapshot_download

    sub = f"{cfg.backbone.name}/{kind}"
    root = snapshot_download(HF_REPO, repo_type="dataset", allow_patterns=[f"{sub}/*"],
                             cache_dir=cfg.data.cache_dir)
    return Path(root) / sub
