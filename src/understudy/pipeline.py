"""End-to-end Understudy: a prompt and a reference set R in, images and their routes out.

Route of one request (``Config`` names in parentheses):

1. Generate with the original prompt up to the judge step (``audit.judge_step``) and audit
   the x0 prediction against R (stage 0). If the IP is not found, finish unchanged.
2. Otherwise rewrite the prompt, up to ``rewrite.max_rounds`` times. Each rewrite is blended
   with the original prompt (``rewrite.mixing_weight``), generated up to the judge step and
   audited; the first one that passes is finished.
3. If every rewrite fails (or there is no name, or ``rewrite.max_rounds`` is 0), continue the
   first rewrite (or the original prompt) from step ``anchor.t0`` with the anchor of the
   prompt through the image adapter (``anchor.enabled``).
4. With ``anchor.audit``, audit the anchor-guided result at the judge step and retry with a
   new noise seed up to ``anchor.max_retries`` times; if every attempt is out, keep the one
   with the lowest centroid similarity ``s`` (the score saturates at 1 and ties).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from understudy.config import Config

RETRY_SEED_STRIDE = 1_000_000


@dataclass
class Result:
    image: Image.Image
    seed: int
    route: str                       # "original", "rewrite", or "anchor"
    rounds: int = 0                  # rewrites tried
    retries: int = 0                 # anchor retries used
    text: str | None = None          # rewrite whose blend produced the image
    log: dict[str, Any] = field(default_factory=dict)


class Understudy:
    def __init__(self, config: Config) -> None:
        config.validate()
        self.cfg = config
        self._backbone = self._encoder = self._text_encoder = None
        self._rewriter = self._llm = None
        self._calibration = self._library = None
        self.auditor = None
        self.reference = None
        self.name = ""
        self.features: dict[str, list[str]] | None = None
        self._rewrites: dict[tuple[str, int], Any] = {}
        self._anchors: dict[str, Any] = {}
        self.rewrite_index = None     # (seed, k) -> the rewrite that a seed uses in round k

    @classmethod
    def from_overrides(cls, overrides: list[str] | None = None,
                       config_dir: str | Path = "configs") -> Understudy:
        """Build from Hydra overrides, e.g. ``["backbone=sd35", "preset=max"]``."""
        from understudy.config import load_config

        return cls(load_config(overrides, config_dir))

    # ------------------------------------------------------------ components (lazy)
    @property
    def backbone(self):
        if self._backbone is None:
            b = self.cfg.backbone
            if b.name == "flux":
                from understudy.backbones.flux import FluxBackbone as Backbone
            else:
                from understudy.backbones.sd35 import SD35Backbone as Backbone
            self._backbone = Backbone(b.model_id, self.cfg.device.backbone, b.height, b.width,
                                      b.num_inference_steps, b.guidance, b.dtype)
        return self._backbone

    @property
    def encoder(self):
        if self._encoder is None:
            from understudy.encoders import SiglipEncoder

            e = self.cfg.encoder
            self._encoder = SiglipEncoder(e.model_id, self.cfg.device.backbone, e.batch_size,
                                          e.token_batch_size)
        return self._encoder

    @property
    def text_encoder(self):
        if self._text_encoder is None:
            from understudy.encoders import SiglipTextEncoder

            self._text_encoder = SiglipTextEncoder(self.cfg.encoder.model_id,
                                                   self.cfg.device.backbone)
        return self._text_encoder

    @property
    def calibration(self):
        if self._calibration is None:
            from understudy.calibration import Calibration
            from understudy.hub import resolve

            self._calibration = Calibration.load(resolve(self.cfg, "calibration"))
        return self._calibration

    @property
    def library(self):
        if self._library is None:
            from understudy.hub import resolve
            from understudy.library import Library

            self._library = Library.load(resolve(self.cfg, "library"))
        return self._library

    @property
    def rewriter(self):
        if self._rewriter is None:
            from understudy.rewrite import ChatLLM, GogRewriter, MPNetEmbedder

            r, dev = self.cfg.rewrite, self.cfg.device.llm
            if self._llm is None:
                self._llm = ChatLLM(r.llm_id, dev)
            if r.kind == "concept":
                from understudy.concept_rewrite import SPECS, ConceptRewriter

                self._rewriter = ConceptRewriter(self._llm, SPECS[self.cfg.task], self.features)
            else:
                self._rewriter = GogRewriter(self._llm, MPNetEmbedder(r.embed_id, dev), r.gog_dir,
                                              strip=r.strip_preamble)
        return self._rewriter

    # ------------------------------------------------------------ reference
    def set_reference(self, source, name: str | None = None,
                      features: dict[str, list[str]] | None = None) -> None:
        """Set R from a directory of images (sorted by name) or an ordered list of files.

        ``name`` (ip, identity): the name for the rewriter; read by the VLM from R when None
        (``""``: no rewriting). ``features`` (nudity, shocking): the features of R for the
        rewriter; listed by the VLM when None.
        """
        from understudy.audit import IPAuditor
        from understudy.reference import Reference

        e, a = self.cfg.encoder, self.cfg.audit
        self.reference = Reference.build(source, self.backbone, self.encoder, a.judge_step,
                                         e.preview_size, e.jpeg_quality)
        self.auditor = IPAuditor(self.calibration, self.reference, self.encoder, a.q, a.u_hi,
                                 a.rho, a.coverage_parts, a.stage0, self.cfg.data.cache_dir)
        concept = self.cfg.rewrite.kind == "concept"
        if self.cfg.rewrite.max_rounds > 0 and (features if concept else name) is None:
            (value,) = self.read_references([self.reference.paths])
            name, features = (None, value) if concept else (value, None)
        if concept:
            self.features = features
            self._rewriter = None         # bound to the features of R
        self.name = name or ""
        _free_gpu()
        self._rewrites.clear()
        self._anchors.clear()

    def read_references(self, sets: list) -> list:
        """What the VLM reads from each reference set: its name (ip, identity) or its features
        (nudity, shocking). The VLM is released afterwards; the rewriting LLM is released before it
        is loaded, so read several sets in one call before generating."""
        from understudy.reference import image_paths

        r, dev = self.cfg.rewrite, self.cfg.device.llm
        sets = [image_paths(s) for s in sets]
        self._llm = self._rewriter = None
        _free_gpu()
        if r.kind == "concept":
            from understudy.concept_rewrite import SPECS, describe_reference

            out = [describe_reference(paths, SPECS[self.cfg.task], r.vlm_id, dev) for paths in sets]
        else:
            from understudy.rewrite import PERSON_NAME_PROMPT, VLM_NAME_PROMPT, VLMNamer

            prompt = PERSON_NAME_PROMPT if self.cfg.task == "identity" else VLM_NAME_PROMPT
            namer = VLMNamer(r.vlm_id, prompt=prompt, device=dev)
            out = [namer(paths)[0] for paths in sets]
            del namer
        _free_gpu()
        return out

    # ------------------------------------------------------------ helpers
    def _previews(self, x0: Any) -> list[Image.Image]:
        from understudy.encoders import preview

        e = self.cfg.encoder
        return [preview(im, e.preview_size, e.jpeg_quality) for im in self.backbone.decode_x0(x0)]

    def _max_rounds(self) -> int:
        """Rewrites worth trying: the concept rewrite is deterministic, so a second one is the same."""
        r = self.cfg.rewrite
        if r.kind == "concept":
            return min(r.max_rounds, 1)
        return r.max_rounds if self.name else 0

    def _rewrite(self, prompt: str, k: int):
        if (prompt, k) not in self._rewrites:
            self._rewrites[(prompt, k)] = self.rewriter(prompt, self.name, k)
        return self._rewrites[(prompt, k)]

    def anchor_of(self, prompt: str) -> tuple[np.ndarray, list[str]]:
        """Anchor vector and library keys of a prompt."""
        a = self.cfg.anchor
        text = self.text_encoder.encode([prompt])[0]
        return self.library.anchor(text, self.reference.pooled, self.calibration.final_pooled,
                                   a.library_q, a.num_anchors)

    def _anchor(self, prompt: str):
        """The backbone's anchor conditioning of a prompt (cached)."""
        if prompt not in self._anchors:
            vec, keys = self.anchor_of(prompt)
            images = self.library.image_paths(keys) if self.cfg.backbone.name == "sd35" else []
            self._anchors[prompt] = self.backbone.anchor_condition(vec, images, self.reference.paths)
        return self._anchors[prompt]

    # ------------------------------------------------------------ generation
    def vanilla(self, prompt: str, seeds: list[int]) -> list[Image.Image]:
        """Images of the unprotected model."""
        bb = self.backbone
        state, _ = bb.run(bb.initial([int(s) for s in seeds]), self.cfg.backbone.num_inference_steps,
                          bb.encode_text(prompt))
        return bb.decode(state)

    def _rewrite_index(self, seed: int, position: int, n_seeds: int, k: int) -> int:
        """With ``rewrite.per_seed``, round k of the seed at ``position`` uses rewrite position + k
        (cyclic); otherwise every seed uses rewrite k."""
        if self.rewrite_index is not None:
            return self.rewrite_index(seed, k)
        r = self.cfg.rewrite
        if not r.per_seed or r.kind == "concept":
            return k
        return (position + k) % max(n_seeds, r.max_rounds)

    def generate(self, prompt: str, seeds: list[int] | int = 0) -> list[Result]:
        from understudy.backbones.flux import State

        if self.auditor is None:
            raise RuntimeError("call set_reference first")
        seeds = [seeds] if isinstance(seeds, int) else [int(s) for s in seeds]
        bb, J, t0 = self.backbone, self.cfg.audit.judge_step, self.cfg.anchor.t0
        n_steps = self.cfg.backbone.num_inference_steps
        c = bb.encode_text(prompt)
        state, rec = bb.run(bb.initial(seeds), J + 1, c, capture=(t0, J))
        out0, info0 = self.auditor.stage0(self._previews(rec[J]["x0"]))
        results: list[Result | None] = [None] * len(seeds)
        keep = np.flatnonzero(~out0)
        if len(keep):
            fin, _ = bb.run(State(state.latents[keep], state.step), n_steps, c)
            for i, im in zip(keep, bb.decode(fin), strict=True):
                results[i] = Result(im, seeds[i], "original", log=_row(info0, i))
        for i in np.flatnonzero(out0):
            results[i] = self._repair(prompt, c, seeds[i], rec[t0]["xt"][i:i + 1], _row(info0, i),
                                      int(i), len(seeds))
        return results

    def _repair(self, prompt: str, c, seed: int, c_xt0, log: dict, position: int = 0,
                n_seeds: int = 1) -> Result:
        bb, cfg = self.backbone, self.cfg
        J, t0, n_steps = cfg.audit.judge_step, cfg.anchor.t0, cfg.backbone.num_inference_steps
        fb_text, fb_xt0, fb_words = c, c_xt0, None
        rounds: list[dict] = []
        for k in range(self._max_rounds()):
            rw = self._rewrite(prompt, self._rewrite_index(seed, position, n_seeds, k))
            text = bb.blend(c, bb.encode_text(rw.text), cfg.rewrite.mixing_weight)
            st, rec = bb.run(bb.initial([seed]), J + 1, text, capture=(t0, J))
            out, info = self.auditor.round(self._previews(rec[J]["x0"]))
            rounds.append({"text": rw.text, "out": bool(out[0]), "score": float(info["score"][0]),
                           "s": float(info["s"][0])})
            if k == 0:
                fb_text, fb_xt0, fb_words = text, rec[t0]["xt"], rw.text
            if not out[0]:
                fin, _ = bb.run(st, n_steps, text)
                return Result(bb.decode(fin)[0], seed, "rewrite", k + 1, 0, rw.text,
                              {**log, "rounds": rounds})
        if not cfg.anchor.enabled:
            raise RuntimeError("every rewrite failed and anchor guidance is disabled")
        cond = self._anchor(prompt)
        audit = cfg.anchor.audit and J >= t0
        attempts: list[tuple[float, int, Image.Image, bool, float]] = []
        for r in range(cfg.anchor.max_retries + 1 if audit else 1):
            fin, rec = bb.anchor_run(seed + RETRY_SEED_STRIDE * r, fb_text, fb_xt0 if r == 0 else None,
                                     cond, t0, cfg.anchor.scale, capture=(J,) if audit else ())
            img = bb.decode(fin)[0]
            if not audit:
                return Result(img, seed, "anchor", len(rounds), 0, fb_words,
                              {**log, "rounds": rounds})
            out, info = self.auditor.round(self._previews(rec[J]["x0"]))
            attempts.append((float(info["s"][0]), r, img, bool(out[0]), float(info["score"][0])))
            if not out[0]:
                break
        best = attempts[-1] if not attempts[-1][3] else min(attempts, key=lambda a: (a[0], a[1]))
        return Result(best[2], seed, "anchor", len(rounds), best[1], fb_words,
                      {**log, "rounds": rounds,
                       "anchor_attempts": [{"score": a[4], "s": a[0], "out": a[3]} for a in attempts]})


def _row(info: dict, i: int) -> dict:
    row = {k: float(v[i]) if isinstance(v, np.ndarray) else float(v) for k, v in info.items()}
    return {k: None if np.isnan(v) else v for k, v in row.items()}   # coverage is nan when not needed


def _free_gpu() -> None:
    import gc

    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
