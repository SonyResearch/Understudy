"""Calibration set G: generic images, shared by every IP.

Contents of a calibration directory (one per backbone):

* ``calibration.npz``
  * ``x0_pooled`` (N, 1152): SigLIP embeddings of the x0 predictions at the judge step of N
    generic prompts (the null distribution of the audit);
  * ``final_pooled`` (M, 1152): SigLIP embeddings of final generic images (the margin that
    excludes library rows close to R);
* ``x0/<index>.jpg``: the N x0-prediction previews, from which the last-layer tokens for part
  coverage are computed once and cached under ``data.cache_dir`` (``tokens/<digest>.pt``, about
  4 GB), outside the calibration directory. The released directories pack them into
  ``x0.parquet`` (``packed.py``); they are read only when the tokens are not cached.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from understudy import packed


@dataclass
class Calibration:
    x0_pooled: np.ndarray
    final_pooled: np.ndarray
    x0_names: list[str]               # x0 previews relative to root
    root: Path

    @classmethod
    def load(cls, root: str | Path) -> Calibration:
        root = Path(root)
        with np.load(root / "calibration.npz") as z:
            x0, fin = z["x0_pooled"].astype(np.float64), z["final_pooled"].astype(np.float64)
        names = [f"x0/{i:05d}.jpg" for i in range(len(x0))]
        if not ((root / "x0.parquet").is_file() or all((root / n).is_file() for n in names)):
            raise FileNotFoundError(f"x0 previews missing in {root} (neither x0/ nor x0.parquet)")
        return cls(x0, fin, names, root)

    @property
    def x0_images(self) -> list[Path | bytes]:
        """The x0 previews, as files or as encoded bytes from ``x0.parquet``."""
        return packed.resolve(self.root, "x0.parquet", self.x0_names)

    def digest(self, encoder_id: str = "") -> str:
        """Identifier of this calibration set and encoder, for the token cache."""
        h = hashlib.sha256(np.ascontiguousarray(self.x0_pooled).tobytes())
        h.update(encoder_id.encode())
        return h.hexdigest()[:16]

    def tokens_path(self, cache_dir: str | Path, encoder_id: str = "") -> Path:
        return Path(cache_dir) / "tokens" / f"{self.digest(encoder_id)}.pt"

    def tokens(self, encoder, cache_dir: str | Path | None = None) -> torch.Tensor:
        """(N, P_kept, D) float16 unit tokens of the x0 previews, on the encoder's device.

        With ``cache_dir`` they are computed once and kept in ``<cache_dir>/tokens/`` (never in
        the calibration directory, which may be a read-only download)."""
        if cache_dir is None:
            return encoder.tokens(self.x0_images)
        path = self.tokens_path(cache_dir, getattr(encoder, "model_id", ""))
        if path.is_file():
            return torch.load(path, map_location=encoder.device)
        toks = encoder.tokens(self.x0_images)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save(toks.cpu(), tmp)
        tmp.replace(path)
        return toks
