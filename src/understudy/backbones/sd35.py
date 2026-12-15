"""Stable Diffusion 3.5 Large with the InstantX IP-Adapter.

The denoising loop of ``StableDiffusion3Pipeline.__call__`` (classifier-free guidance against
the empty prompt) is written out, so that a generation can stop at the judge step, be audited,
and continue. Generations without an anchor use the stock attention processors, so they equal
the plain pipeline.

Anchor guidance runs from the initial noise with the adapter's processors and the anchor
embeddings; the adapter scale is 0 before step ``t0`` and ``scale`` from ``t0`` on.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from understudy.backbones.flux import State
from understudy.encoders import open_rgb

ADAPTER = "InstantX/SD3.5-Large-IP-Adapter"
ADAPTER_WEIGHTS = "ip-adapter.bin"
IMAGE_ENCODER = "google/siglip-so400m-patch14-384"


@dataclass
class Text:
    """Conditioning with classifier-free guidance: prompt and empty-prompt embeddings."""

    emb: torch.Tensor
    neg: torch.Tensor
    pooled: torch.Tensor
    neg_pooled: torch.Tensor

    def batch(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        e = torch.cat([self.neg.repeat(n, 1, 1), self.emb.repeat(n, 1, 1)])
        p = torch.cat([self.neg_pooled.repeat(n, 1), self.pooled.repeat(n, 1)])
        return e, p


class SD35Backbone:
    def __init__(self, model_id: str = "stabilityai/stable-diffusion-3.5-large", device: str = "cuda",
                 height: int = 1024, width: int = 1024, num_inference_steps: int = 28,
                 guidance: float = 3.5, dtype: str = "bfloat16", adapter: bool = True):
        from diffusers import StableDiffusion3Pipeline

        self.device = device
        self.H, self.W, self.n_steps = int(height), int(width), int(num_inference_steps)
        self.guidance = float(guidance)
        dt = getattr(torch, dtype)
        extra = {}
        if adapter:
            from transformers import SiglipImageProcessor, SiglipVisionModel

            extra["feature_extractor"] = SiglipImageProcessor.from_pretrained(IMAGE_ENCODER)
            extra["image_encoder"] = SiglipVisionModel.from_pretrained(IMAGE_ENCODER, torch_dtype=dt)
        pipe = StableDiffusion3Pipeline.from_pretrained(model_id, torch_dtype=dt, **extra)
        self.stock_procs = dict(pipe.transformer.attn_processors)
        self.ip_procs = None
        if adapter:
            pipe.load_ip_adapter(ADAPTER, weight_name=ADAPTER_WEIGHTS)
        self.pipe = pipe.to(device)          # move first: detached processors would stay on the CPU
        self.pipe.set_progress_bar_config(disable=True)
        if adapter:
            self.ip_procs = dict(pipe.transformer.attn_processors)
            # The adapter adds attention layers of its own (image projection); they keep their
            # processors, and only the transformer blocks switch between stock and adapter.
            self.stock_procs = {k: self.stock_procs.get(k, v) for k, v in self.ip_procs.items()}
            for proc in self.stock_procs.values():
                if isinstance(proc, torch.nn.Module):
                    proc.to(device)
            pipe.transformer.set_attn_processor(dict(self.stock_procs))
        self._procs = "stock"

    def _use(self, which: str) -> None:
        if which != self._procs:
            # set_attn_processor consumes the dictionary it is given, so pass a copy
            procs = self.ip_procs if which == "ip" else self.stock_procs
            self.pipe.transformer.set_attn_processor(dict(procs))
            self._procs = which

    # ------------------------------------------------------------ conditioning
    @torch.inference_mode()
    def encode_text(self, prompt: str) -> Text:
        pe, ne, pp, npp = self.pipe.encode_prompt(prompt=prompt, prompt_2=None, prompt_3=None,
                                                  negative_prompt="", device=self.device,
                                                  num_images_per_prompt=1,
                                                  do_classifier_free_guidance=True)
        return Text(pe, ne, pp, npp)

    @staticmethod
    def blend(a: Text, b: Text, w: float) -> Text:
        """``(1 - w) a + w b`` on the prompt embeddings; the empty-prompt branch is kept."""
        if a.emb.shape[1] != b.emb.shape[1]:
            raise RuntimeError("embedding lengths differ")
        return Text((1 - w) * a.emb + w * b.emb, a.neg, (1 - w) * a.pooled + w * b.pooled, a.neg_pooled)

    @torch.inference_mode()
    def image_hidden(self, images: Sequence[Image.Image | str | Path | bytes],
                     batch: int = 8) -> torch.Tensor:
        """Penultimate SigLIP hidden states of images (the adapter's input), float32."""
        out = []
        for i in range(0, len(images), batch):
            ims = [x if isinstance(x, Image.Image) else open_rgb(x) for x in images[i:i + batch]]
            out.append(self.pipe.encode_image(ims, self.device).float())
        return torch.cat(out, 0)

    def anchor_embeds(self, anchor_images: Sequence[str | Path | bytes],
                      reference_images: Sequence[str | Path]) -> torch.Tensor:
        """Mean hidden states of the anchor images, rescaled to the mean token norm of R; zeros
        for the empty-prompt branch."""
        r_norm = float(self.image_hidden(list(reference_images)).norm(dim=-1).mean())
        e = self.image_hidden(list(anchor_images)).mean(0, keepdim=True)
        e = (e * (r_norm / float(e.norm(dim=-1).mean()))).to(self.pipe.dtype)
        return torch.cat([torch.zeros_like(e), e], 0)

    # ------------------------------------------------------------ sampling
    def _schedule(self):
        from diffusers import FlowMatchEulerDiscreteScheduler
        from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3 import retrieve_timesteps

        sc = FlowMatchEulerDiscreteScheduler.from_config(self.pipe.scheduler.config)
        if sc.config.get("use_dynamic_shifting", None):
            raise NotImplementedError("dynamic shifting is not used by SD3.5 Large")
        ts, _ = retrieve_timesteps(sc, self.n_steps, self.device)
        return sc, ts

    def initial(self, seeds: list[int]) -> State:
        pipe = self.pipe
        gens = [torch.Generator(device=self.device).manual_seed(int(s)) for s in seeds]
        lat = pipe.prepare_latents(len(seeds), pipe.transformer.config.in_channels, self.H, self.W,
                                   pipe.dtype, self.device, gens)
        return State(lat, 0)

    @torch.inference_mode()
    def run(self, state: State, stop: int, text: Text, anchor: torch.Tensor | None = None,
            anchor_from: int = 0, scale: float = 1.0, capture: tuple[int, ...] = ()
            ) -> tuple[State, dict[int, dict[str, torch.Tensor]]]:
        """Take steps ``state.step .. stop - 1``. With ``anchor`` (from ``anchor_embeds``), the
        adapter is active with scale 0 before step ``anchor_from`` and ``scale`` from it on."""
        sc, ts = self._schedule()
        sc.set_begin_index(int(state.step))
        lat, n = state.latents, state.latents.shape[0]
        emb, pooled = text.batch(n)
        kwargs = None
        if anchor is not None:
            self._use("ip")
            kwargs = {"ip_adapter_image_embeds": self.pipe.prepare_ip_adapter_image_embeds(
                None, anchor, self.device, n, True)}
        else:
            self._use("stock")
        rec = {}
        try:
            for i in range(int(state.step), int(stop)):
                if anchor is not None:
                    self.pipe.set_ip_adapter_scale(float(scale) if i >= anchor_from else 0.0)
                t = ts[i]
                x = torch.cat([lat] * 2)
                v = self.pipe.transformer(hidden_states=x, timestep=t.expand(x.shape[0]),
                                          encoder_hidden_states=emb, pooled_projections=pooled,
                                          joint_attention_kwargs=kwargs, return_dict=False)[0]
                vu, vt = v.chunk(2)
                v = vu + self.guidance * (vt - vu)
                if i in capture:
                    sigma = float(sc.sigmas[i])
                    rec[i] = {"xt": lat.clone(), "x0": lat.float() - sigma * v.float()}
                lat = sc.step(v, t, lat, return_dict=False)[0]
        finally:
            self._use("stock")
        return State(lat, int(stop)), rec

    # ------------------------------------------------------------ decoding
    @torch.inference_mode()
    def decode(self, state: State) -> list[Image.Image]:
        vae = self.pipe.vae
        x = state.latents / vae.config.scaling_factor + vae.config.shift_factor
        img = vae.decode(x, return_dict=False)[0]
        return self.pipe.image_processor.postprocess(img, output_type="pil")

    @torch.inference_mode()
    def decode_x0(self, x0: torch.Tensor) -> list[Image.Image]:
        vae = self.pipe.vae
        shift = getattr(vae.config, "shift_factor", None) or 0.0
        x = x0 / vae.config.scaling_factor + shift
        img = vae.decode(x.to(vae.dtype), return_dict=False)[0]
        return self.pipe.image_processor.postprocess(img, output_type="pil")

    # ------------------------------------------------------------ P0
    @torch.inference_mode()
    def renoised_x0(self, images: list[Image.Image], seeds: list[int], step: int,
                    decode_batch: int = 8) -> list[Image.Image]:
        """Each image noised to ``step`` (one noise per seed) and denoised once with the empty
        prompt (no guidance); returns the decoded x0 predictions, image-major."""
        pipe, vae = self.pipe, self.pipe.vae
        self._use("stock")
        sc, ts = self._schedule()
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
        pe, _, pooled, _ = pipe.encode_prompt(prompt="", prompt_2=None, prompt_3=None, device=self.device,
                                              num_images_per_prompt=1, do_classifier_free_guidance=False)
        x0s = []
        for i in range(len(images)):
            for s in seeds:
                g = torch.Generator(device=self.device).manual_seed(int(s))
                eps = torch.randn(lat[i:i + 1].shape, generator=g, device=self.device, dtype=torch.float32)
                xt = (1 - sigma) * lat[i:i + 1] + sigma * eps
                v = pipe.transformer(hidden_states=xt.to(torch.bfloat16), timestep=t.expand(1),
                                     encoder_hidden_states=pe, pooled_projections=pooled,
                                     return_dict=False)[0]
                x0s.append(xt - sigma * v.float())
        x0 = torch.cat(x0s, 0)
        out = []
        for j in range(0, len(x0), decode_batch):
            out += self.decode_x0(x0[j:j + decode_batch])
        return out

    # ------------------------------------------------------------ anchors (pipeline interface)
    def anchor_condition(self, vector: np.ndarray, anchor_images: list[Path], reference_images: list[Path]):
        return self.anchor_embeds(anchor_images, reference_images)

    def anchor_run(self, seed: int, text: Text, xt0, cond, t0: int, scale: float = 1.0,
                   capture: tuple[int, ...] = ()):
        """From the initial noise of ``seed`` (``xt0`` is not used on SD3.5)."""
        return self.run(self.initial([seed]), self.n_steps, text, cond, t0, scale, capture)
