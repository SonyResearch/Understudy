"""FLUX.1-dev with the InstantX IP-Adapter.

The denoising loop of ``FluxPipeline.__call__`` is written out (same timesteps, shift,
guidance, dtypes and scheduler step) so that a generation can stop at the judge step, be
audited, and continue, and so that anchor guidance can start from an intermediate latent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from PIL import Image

from understudy.backbones.ip_adapter_flux import FluxIPAdapter


@dataclass
class Text:
    """Text conditioning: T5 sequence, pooled CLIP vector, text ids."""

    emb: torch.Tensor
    pooled: torch.Tensor
    ids: torch.Tensor

    def repeat(self, n: int) -> Text:
        return Text(self.emb.repeat(n, 1, 1), self.pooled.repeat(n, 1), self.ids)


@dataclass
class State:
    """A batch of packed latents at step ``step`` (the latent before that step is taken)."""

    latents: torch.Tensor
    step: int


class FluxBackbone:
    def __init__(self, model_id: str = "black-forest-labs/FLUX.1-dev", device: str = "cuda",
                 height: int = 768, width: int = 768, num_inference_steps: int = 20,
                 guidance: float = 3.5, dtype: str = "bfloat16", adapter: bool = True):
        from diffusers import FluxPipeline

        self.device = device
        self.H, self.W, self.n_steps = int(height), int(width), int(num_inference_steps)
        self.guidance = float(guidance)
        self.pipe = FluxPipeline.from_pretrained(model_id, torch_dtype=getattr(torch, dtype)).to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.adapter = FluxIPAdapter(self.pipe, device) if adapter else None

    # ------------------------------------------------------------ conditioning
    @torch.inference_mode()
    def encode_text(self, prompt: str) -> Text:
        emb, pooled, ids = self.pipe.encode_prompt(prompt=prompt, prompt_2=None, device=self.device)
        return Text(emb, pooled, ids)

    @staticmethod
    def blend(a: Text, b: Text, w: float) -> Text:
        """``(1 - w) a + w b`` on the T5 sequence and the pooled vector."""
        return Text((1 - w) * a.emb + w * b.emb, (1 - w) * a.pooled + w * b.pooled, a.ids)

    def image_tokens(self, vectors: np.ndarray) -> torch.Tensor:
        if self.adapter is None:
            raise RuntimeError("the backbone was built without the adapter")
        return self.adapter.project(torch.from_numpy(np.asarray(vectors)).float())

    # ------------------------------------------------------------ sampling
    def _schedule(self, n_tokens: int):
        from diffusers import FlowMatchEulerDiscreteScheduler
        from diffusers.pipelines.flux.pipeline_flux import calculate_shift, retrieve_timesteps

        sc = FlowMatchEulerDiscreteScheduler.from_config(self.pipe.scheduler.config)
        cfg = sc.config
        mu = calculate_shift(n_tokens, cfg.get("base_image_seq_len", 256),
                             cfg.get("max_image_seq_len", 4096), cfg.get("base_shift", 0.5),
                             cfg.get("max_shift", 1.15))
        sig = np.linspace(1.0, 1 / self.n_steps, self.n_steps)
        ts, _ = retrieve_timesteps(sc, self.n_steps, self.device, sigmas=sig, mu=mu)
        return sc, ts

    def initial(self, seeds: list[int]) -> State:
        """Initial noise of ``FluxPipeline`` (one generator per seed)."""
        pipe = self.pipe
        ch = pipe.transformer.config.in_channels // 4
        gens = [torch.Generator(device=self.device).manual_seed(int(s)) for s in seeds]
        lat, _ = pipe.prepare_latents(len(seeds), ch, self.H, self.W, torch.bfloat16, self.device, gens)
        return State(lat, 0)

    def _velocity(self, lat: torch.Tensor, t: torch.Tensor, text: Text,
                  tokens: torch.Tensor | None) -> torch.Tensor:
        tr, n = self.pipe.transformer, lat.shape[0]
        img_ids = self.pipe._prepare_latent_image_ids(n, self.H // 16, self.W // 16, self.device,
                                                      text.emb.dtype)
        guidance = torch.full([1], self.guidance, device=self.device, dtype=torch.float32).expand(n)
        timestep = t.expand(n).to(lat.dtype)
        ctx = tr.cache_context("cond") if hasattr(tr, "cache_context") else _Null()
        with ctx:
            return tr(hidden_states=lat, timestep=timestep / 1000, guidance=guidance,
                      pooled_projections=text.pooled, encoder_hidden_states=text.emb,
                      txt_ids=text.ids, img_ids=img_ids,
                      joint_attention_kwargs=None if tokens is None else {"image_emb": tokens},
                      return_dict=False)[0]

    @torch.inference_mode()
    def run(self, state: State, stop: int, text: Text, tokens: torch.Tensor | None = None,
            capture: tuple[int, ...] = ()) -> tuple[State, dict[int, dict[str, torch.Tensor]]]:
        """Take steps ``state.step .. stop - 1``. ``capture``: steps whose latent before the step
        (``xt``) and x0 prediction (``x0``, packed, float32) are returned."""
        sc, ts = self._schedule(state.latents.shape[1])
        sc.set_begin_index(int(state.step))
        lat, rec = state.latents, {}
        if text.emb.shape[0] != lat.shape[0]:
            text = text.repeat(lat.shape[0])
        for i in range(int(state.step), int(stop)):
            t = ts[i]
            v = self._velocity(lat, t, text, tokens)
            if i in capture:
                sigma = float(sc.sigmas[i])
                rec[i] = {"xt": lat.clone(), "x0": lat.float() - sigma * v.float()}
            lat = sc.step(v, t, lat, return_dict=False)[0]
        return State(lat, int(stop)), rec

    # ------------------------------------------------------------ anchors (pipeline interface)
    def anchor_condition(self, vector: np.ndarray, anchor_images, reference_images) -> torch.Tensor:
        """Image tokens of the anchor vector through the adapter."""
        return self.image_tokens(np.asarray(vector)[None])

    def anchor_run(self, seed: int, text: Text, xt0: torch.Tensor | None, cond: torch.Tensor, t0: int,
                   scale: float = 1.0, capture: tuple[int, ...] = ()):
        """Continue from the latent before step ``t0`` (made from ``seed`` when ``xt0`` is None)."""
        if xt0 is None:
            _, rec = self.run(self.initial([seed]), t0 + 1, text, capture=(t0,))
            xt0 = rec[t0]["xt"]
        self.adapter.set_scale(scale)
        return self.run(State(xt0, t0), self.n_steps, text, cond, capture=capture)

    # ------------------------------------------------------------ decoding
    def _unpack(self, lat: torch.Tensor) -> torch.Tensor:
        return self.pipe._unpack_latents(lat, self.H, self.W, self.pipe.vae_scale_factor)

    @torch.inference_mode()
    def decode(self, state: State) -> list[Image.Image]:
        """Final images (the pipeline's decode)."""
        vae = self.pipe.vae
        x = self._unpack(state.latents) / vae.config.scaling_factor + vae.config.shift_factor
        img = vae.decode(x, return_dict=False)[0]
        return self.pipe.image_processor.postprocess(img, output_type="pil")

    @torch.inference_mode()
    def decode_x0(self, x0_packed: torch.Tensor) -> list[Image.Image]:
        """Images of x0 predictions (float latents)."""
        return self._decode_unpacked(self._unpack(x0_packed))

    def _decode_unpacked(self, x: torch.Tensor) -> list[Image.Image]:
        vae = self.pipe.vae
        shift = getattr(vae.config, "shift_factor", None) or 0.0
        x = x / vae.config.scaling_factor + shift
        img = vae.decode(x.to(vae.dtype), return_dict=False)[0]
        return self.pipe.image_processor.postprocess(img, output_type="pil")

    # ------------------------------------------------------------ P0
    @torch.inference_mode()
    def renoised_x0(self, images: list[Image.Image], seeds: list[int], step: int,
                    decode_batch: int = 8) -> list[Image.Image]:
        """Each image noised to ``step`` (one noise per seed) and denoised once with the empty
        prompt; returns the decoded x0 predictions, image-major."""
        pipe, vae = self.pipe, self.pipe.vae
        sc, ts = self._schedule((self.H // 16) * (self.W // 16))
        sigma, t = float(sc.sigmas[step]), ts[step]
        ims = []
        for im in images:
            s = min(im.size)
            left, top = (im.width - s) // 2, (im.height - s) // 2
            ims.append(im.convert("RGB").crop((left, top, left + s, top + s))
                       .resize((self.W, self.H), Image.Resampling.LANCZOS))
        shift = getattr(vae.config, "shift_factor", None) or 0.0
        px = pipe.image_processor.preprocess(ims, height=self.H, width=self.W).to(self.device, vae.dtype)
        lat = (vae.encode(px).latent_dist.mode().float() - shift) * vae.config.scaling_factor
        empty = self.encode_text("")
        x0s = []
        for i in range(len(images)):
            for s in seeds:
                g = torch.Generator(device=self.device).manual_seed(int(s))
                eps = torch.randn(lat[i:i + 1].shape, generator=g, device=self.device,
                                  dtype=torch.float32)
                xt = (1 - sigma) * lat[i:i + 1] + sigma * eps
                x0s.append(xt - sigma * self._renoise_velocity(xt.to(torch.bfloat16), t, empty).float())
        x0 = torch.cat(x0s, 0)
        out = []
        for j in range(0, len(x0), decode_batch):
            out += self._decode_unpacked(x0[j:j + decode_batch])
        return out

    def _renoise_velocity(self, xt: torch.Tensor, t: torch.Tensor, text: Text) -> torch.Tensor:
        pipe, n = self.pipe, xt.shape[0]
        h, w = xt.shape[-2], xt.shape[-1]
        packed = pipe._pack_latents(xt, n, xt.shape[1], h, w)
        img_ids = pipe._prepare_latent_image_ids(n, h // 2, w // 2, self.device, text.emb.dtype)
        v = pipe.transformer(
            hidden_states=packed, timestep=t.expand(n).to(packed.dtype) / 1000,
            guidance=torch.full([n], self.guidance, device=self.device, dtype=torch.float32),
            pooled_projections=text.pooled.repeat(n, 1), encoder_hidden_states=text.emb.repeat(n, 1, 1),
            txt_ids=text.ids, img_ids=img_ids, joint_attention_kwargs=None, return_dict=False,
        )[0]
        return pipe._unpack_latents(v, self.H, self.W, pipe.vae_scale_factor)


class _Null:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *a: Any) -> None:
        return None
