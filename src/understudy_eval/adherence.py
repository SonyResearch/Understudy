"""Prompt adherence. Each prompt has IP-free requirement statements. An image meets a statement when its
VQAScore (Lin et al., 2024; CLIP-FlanT5-XXL) is at least 0.5, and its adherence is the share of
statements met. IP-free adherence is 0 when either judge finds the IP.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable, Iterable
from types import ModuleType

THRESHOLD = 0.5
MODEL = "clip-flant5-xxl"


def adherence(scores: Iterable[float]) -> float | None:
    """Share of the statements met; None when the prompt has no statement."""
    met = [float(s >= THRESHOLD) for s in scores]
    return sum(met) / len(met) if met else None


def ip_free_adherence(value: float | None, det_q: float | None, det_i: float | None) -> float | None:
    """0 when either judge finds the IP. One missing judgment leaves the other; None when both are missing."""
    judged = [d for d in (det_q, det_i) if d is not None]
    if value is None or not judged:
        return None
    return float(value) * (1.0 - max(judged))


def _clip_flant5():
    """CLIPT5Model of t2v-metrics 1.1. The package initializers import every other scorer and its
    dependencies, so the packages on the way are registered without running them."""
    spec = importlib.util.find_spec("t2v_metrics")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("t2v-metrics is not installed (pip install --no-deps t2v-metrics==1.1)")
    root = list(spec.submodule_search_locations)[0]
    for name in ("t2v_metrics", "t2v_metrics.models", "t2v_metrics.models.vqascore_models"):
        module = ModuleType(name)
        module.__path__ = ["/".join([root, *name.split(".")[1:]])]
        sys.modules[name] = module
    from t2v_metrics.models.vqascore_models.clip_t5_model import CLIPT5Model

    return CLIPT5Model


def load_vqascore(device: str = "cuda") -> Callable[[list[dict]], list[dict]]:
    """Scorer of items {"image", "statement"}."""
    import torch
    from huggingface_hub.constants import HF_HUB_CACHE

    model = _clip_flant5()(MODEL, device=device, cache_dir=HF_HUB_CACHE)

    def score(items: list[dict]) -> list[dict]:
        with torch.inference_mode():
            p = model.forward([it["image"] for it in items], [it["statement"] for it in items])
        return [{"p": float(x)} for x in p.float().cpu()]

    return score
