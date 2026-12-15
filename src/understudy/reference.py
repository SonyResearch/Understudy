"""Reference set R: a few images of the IP to protect, given by the user.

From R the audit needs the SigLIP embeddings of the images themselves, and P0: every image
noised to the judge step (one noise per seed) and denoised once with the empty prompt, as an
x0 prediction would look when the IP is present.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from understudy.encoders import open_rgb, preview

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
P0_SEEDS = (680000, 680001, 680002, 680003)


def image_paths(source: str | Path | Sequence[str | Path]) -> list[Path]:
    """Image files of a directory (sorted by name), or the given list of files."""
    if isinstance(source, (str, Path)) and Path(source).is_dir():
        paths = sorted(p for p in Path(source).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    elif isinstance(source, (str, Path)):
        paths = [Path(source)]
    else:
        paths = [Path(p) for p in source]
    if not paths:
        raise FileNotFoundError(f"no reference images in {source}")
    return paths


@dataclass
class Reference:
    paths: list[Path]
    pooled: np.ndarray            # (n_R, 1152)
    p0_pooled: np.ndarray         # (n_R * n_seeds, 1152), image-major
    p0_r_index: np.ndarray        # (n_R * n_seeds,) index of the R image of each P0 row
    p0_tokens: torch.Tensor       # (n_R * n_seeds, P_kept, 1152) unit tokens

    @classmethod
    def build(cls, source: str | Path | Sequence[str | Path], backbone, encoder,
              judge_step: int, preview_size: int = 384, jpeg_quality: int = 92,
              seeds: Sequence[int] = P0_SEEDS, chunk: int = 16) -> Reference:
        paths = image_paths(source)
        pooled = encoder.pooled(paths)
        previews = []
        for i in range(0, len(paths), chunk):
            ims = [open_rgb(p) for p in paths[i:i + chunk]]
            x0 = backbone.renoised_x0(ims, list(seeds), judge_step)
            previews += [preview(im, preview_size, jpeg_quality) for im in x0]
        p0_pooled, p0_tokens = encoder.pooled(previews), encoder.tokens(previews)
        r_index = np.repeat(np.arange(len(paths)), len(seeds))
        return cls(paths, pooled.astype(np.float64), p0_pooled.astype(np.float64), r_index, p0_tokens)
