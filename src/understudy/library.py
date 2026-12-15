"""Anchor library L and the anchor of a prompt.

The library holds SigLIP embeddings of generic generated images. The anchor of a prompt is
the mean embedding of the ``k`` library images closest to the prompt text (SigLIP text
tower), among the images that are not close to R, rescaled to the mean norm of R. Close to
R means above the upper-``q`` quantile of the generic final images on either similarity
(cosine to the R centroid, maximum cosine to an R image).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from understudy import packed


def _unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def r_similarity(E: np.ndarray, R: np.ndarray) -> dict[str, np.ndarray]:
    L, Ru = _unit(np.atleast_2d(E)), _unit(R)
    mu = _unit(Ru.mean(0))
    return {"centroid": L @ mu, "knn_max": (L @ Ru.T).max(1)}


def margin(generic: np.ndarray, R: np.ndarray, q: float) -> dict[str, float]:
    s = r_similarity(generic, R)
    return {k: float(np.quantile(v, 1.0 - q)) for k, v in s.items()}


def keep_far_from_r(E: np.ndarray, R: np.ndarray, mg: dict[str, float]) -> np.ndarray:
    s = r_similarity(E, R)
    return (s["centroid"] <= mg["centroid"]) & (s["knn_max"] <= mg["knn_max"])


def norm_match(v: np.ndarray, target: float) -> np.ndarray:
    v = np.asarray(v, np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("cannot rescale a zero vector")
    return v * (float(target) / n)


@dataclass
class Library:
    emb: np.ndarray                  # (L, 1152) SigLIP embeddings of the library images
    keys: np.ndarray                 # (L,) identifiers
    images: np.ndarray | None = None  # (L,) image files relative to root (needed by SD3.5);
                                      # the released libraries pack them into images.parquet
    root: Path | None = None

    @classmethod
    def load(cls, root: str | Path) -> Library:
        root = Path(root)
        with np.load(root / "library.npz") as z:
            images = z["image"].astype(str) if "image" in z.files else None
            return cls(z["emb"].astype(np.float64), z["key"].astype(str), images, root)

    def image_files(self, keys: list[str]) -> list[Path | bytes]:
        """The images of ``keys``, as files or as encoded bytes from ``images.parquet``."""
        if self.images is None or self.root is None:
            raise FileNotFoundError("this library has no images")
        index = {str(k): i for i, k in enumerate(self.keys)}
        return packed.resolve(self.root, "images.parquet", [str(self.images[index[k]]) for k in keys])

    def anchor(self, text_emb: np.ndarray, R: np.ndarray, generic_final: np.ndarray,
               q: float = 0.2, k: int = 16) -> tuple[np.ndarray, list[str]]:
        """Anchor vector (1152,) and the keys of the library images it averages."""
        R = np.asarray(R, np.float64)
        keep = np.flatnonzero(keep_far_from_r(self.emb, R, margin(generic_final, R, q)))
        if len(keep) == 0:
            raise RuntimeError("every library image is close to R")
        score = _unit(self.emb[keep]) @ _unit(text_emb)
        idx = keep[np.argsort(-score, kind="stable")[:k]]
        target = float(np.linalg.norm(R, axis=1).mean())
        return norm_match(self.emb[idx].mean(0), target), [str(self.keys[i]) for i in idx]
