"""InstantX FLUX.1-dev IP-Adapter on current diffusers.

The official release (``InstantX/FLUX.1-dev-IP-Adapter``, ``attention_processor.py``) targets
an older diffusers attention API. ``IPAFluxAttnProcessor`` is a line-by-line port of the
official processor to the diffusers >= 0.35 attention call convention, with the official
arithmetic:

* double blocks: ``ip = SDPA(norm_q(q_img), RMSNorm(to_k_ip(e)), to_v_ip(e))`` and
  ``h_img <- h_img + scale * ip``, then ``to_out``;
* single blocks: the query covers text and image tokens, ``h <- h + scale * ip``;
* no rotary embedding on the IP branch.

Without image tokens the stock processor runs, so the adapter-off pass equals FLUX.1-dev.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

REPO = "InstantX/FLUX.1-dev-IP-Adapter"
REVISION = "e44c6d889c951cac03ac806991e8d46c9ce1ddba"
WEIGHTS = "ip-adapter.bin"


class MLPProjModel(nn.Module):
    """Official InstantX projection: 1152 -> 2304 -> 128 x 4096, LayerNorm."""

    def __init__(self, cross_attention_dim: int = 4096, id_embeddings_dim: int = 1152,
                 num_tokens: int = 128):
        super().__init__()
        self.cross_attention_dim = cross_attention_dim
        self.num_tokens = num_tokens
        self.proj = nn.Sequential(
            nn.Linear(id_embeddings_dim, id_embeddings_dim * 2),
            nn.GELU(),
            nn.Linear(id_embeddings_dim * 2, cross_attention_dim * num_tokens),
        )
        self.norm = nn.LayerNorm(cross_attention_dim)

    def forward(self, id_embeds: torch.Tensor) -> torch.Tensor:
        x = self.proj(id_embeds)
        x = x.reshape(-1, self.num_tokens, self.cross_attention_dim)
        return self.norm(x)


class IPAFluxAttnProcessor(nn.Module):
    def __init__(self, hidden_size: int, cross_attention_dim: int, num_tokens: int = 128,
                 scale: float = 1.0):
        super().__init__()
        from diffusers.models.normalization import RMSNorm
        from diffusers.models.transformers.transformer_flux import FluxAttnProcessor

        self.hidden_size = hidden_size
        self.cross_attention_dim = cross_attention_dim
        self.num_tokens = num_tokens
        self.scale = scale
        self.to_k_ip = nn.Linear(cross_attention_dim, hidden_size, bias=False)
        self.to_v_ip = nn.Linear(cross_attention_dim, hidden_size, bias=False)
        self.norm_added_k = RMSNorm(128, eps=1e-5, elementwise_affine=False)
        self._stock = FluxAttnProcessor()

    def __call__(self, attn: Any, hidden_states: torch.Tensor,
                 encoder_hidden_states: torch.Tensor | None = None,
                 attention_mask: torch.Tensor | None = None,
                 image_rotary_emb: torch.Tensor | None = None,
                 image_emb: torch.Tensor | None = None) -> Any:
        if image_emb is None or self.scale == 0:
            return self._stock(attn, hidden_states, encoder_hidden_states, attention_mask,
                               image_rotary_emb)
        from diffusers.models.attention_dispatch import dispatch_attention_fn
        from diffusers.models.embeddings import apply_rotary_emb
        from diffusers.models.transformers.transformer_flux import _get_qkv_projections

        query, key, value, encoder_query, encoder_key, encoder_value = _get_qkv_projections(
            attn, hidden_states, encoder_hidden_states
        )
        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))
        query = attn.norm_q(query)
        key = attn.norm_k(key)

        batch = query.shape[0]
        emb = image_emb.to(query.dtype)
        if emb.shape[0] == 1 and batch > 1:
            emb = emb.expand(batch, -1, -1)
        ip_key = self.to_k_ip(emb).unflatten(-1, (attn.heads, -1))
        ip_value = self.to_v_ip(emb).unflatten(-1, (attn.heads, -1))
        ip_key = self.norm_added_k(ip_key)

        if attn.added_kv_proj_dim is not None:
            encoder_query = attn.norm_added_q(encoder_query.unflatten(-1, (attn.heads, -1)))
            encoder_key = attn.norm_added_k(encoder_key.unflatten(-1, (attn.heads, -1)))
            encoder_value = encoder_value.unflatten(-1, (attn.heads, -1))
            ip_query = query
            query = torch.cat([encoder_query, query], dim=1)
            key = torch.cat([encoder_key, key], dim=1)
            value = torch.cat([encoder_value, value], dim=1)
        else:
            ip_query = query

        ip_hidden = dispatch_attention_fn(ip_query, ip_key, ip_value)
        ip_hidden = ip_hidden.flatten(2, 3).to(query.dtype)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        hidden = dispatch_attention_fn(query, key, value, attn_mask=attention_mask)
        hidden = hidden.flatten(2, 3).to(query.dtype)

        if encoder_hidden_states is not None:
            enc_len = encoder_hidden_states.shape[1]
            encoder_out, hidden = hidden.split_with_sizes(
                [enc_len, hidden.shape[1] - enc_len], dim=1
            )
            hidden = hidden + self.scale * ip_hidden
            hidden = attn.to_out[0](hidden.contiguous())
            hidden = attn.to_out[1](hidden)
            encoder_out = attn.to_add_out(encoder_out.contiguous())
            return hidden, encoder_out
        return hidden + self.scale * ip_hidden


class FluxIPAdapter:
    """Installs the processors in a FluxPipeline and projects SigLIP embeddings to image tokens."""

    def __init__(self, pipe: Any, device: str, repo: str = REPO, revision: str = REVISION,
                 weight_name: str = WEIGHTS, num_tokens: int = 128, embed_dim: int = 1152):
        from huggingface_hub import hf_hub_download

        tr = pipe.transformer
        hidden = tr.config.num_attention_heads * tr.config.attention_head_dim
        cross = tr.config.joint_attention_dim
        procs: dict[str, Any] = {}
        self.ip_procs: list[IPAFluxAttnProcessor] = []
        for name, proc in tr.attn_processors.items():
            if name.startswith(("transformer_blocks.", "single_transformer_blocks.")):
                p = IPAFluxAttnProcessor(hidden, cross, num_tokens).to(device, dtype=torch.bfloat16)
                procs[name] = p
                self.ip_procs.append(p)
            else:
                procs[name] = proc
        tr.set_attn_processor(procs)
        if len(self.ip_procs) != len(tr.transformer_blocks) + len(tr.single_transformer_blocks):
            raise RuntimeError("unexpected number of attention processors")

        path = hf_hub_download(repo, weight_name, revision=revision)
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.proj = MLPProjModel(cross, embed_dim, num_tokens)
        self.proj.load_state_dict(state["image_proj"], strict=True)
        self.proj = self.proj.to(device, dtype=torch.bfloat16).eval()
        missing, unexpected = nn.ModuleList(self.ip_procs).load_state_dict(
            state["ip_adapter"], strict=False
        )
        missing = [m for m in missing if "to_k_ip" in m or "to_v_ip" in m]
        if missing or unexpected:
            raise RuntimeError(f"IP weights mismatch: missing={missing[:4]} unexpected={unexpected[:4]}")
        self.device = device
        self.set_scale(1.0)

    def set_scale(self, scale: float) -> None:
        for p in self.ip_procs:
            p.scale = float(scale)

    @torch.inference_mode()
    def project(self, embedding: torch.Tensor) -> torch.Tensor:
        """[N, 1152] -> image tokens [N, 128, 4096] (bfloat16)."""
        e = embedding.reshape(-1, embedding.shape[-1]).to(self.device, dtype=torch.bfloat16)
        return self.proj(e)
