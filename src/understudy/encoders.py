"""Image encoder (SigLIP so400m) used by the audit.

Two outputs of one forward pass:

* ``pooled``: the attention-pooled embedding (1152-d), compared with the centroid of R;
* ``tokens``: the 27 x 27 patch tokens of the last layer, without the positions that
  carry fixed-position artifact tokens, used for part coverage.

Generated images are audited through a preview: resized to ``preview_size`` and
stored as JPEG with ``jpeg_quality``, exactly as the statistics were computed.
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image

GRID = 27  # so400m-patch14-384: 27 x 27 patch tokens

# Last-layer positions whose tokens are fixed-position artifacts (high norm or nearly the
# same in every image), found on 256 generic images: token norm or cross-image cosine more
# than 8 robust standard deviations above the median over positions. Index = row * 27 + col.
ARTIFACT_POSITIONS = (
    0, 1, 2, 22, 23, 24, 25, 53, 79, 80, 81, 106, 107, 108, 133, 134, 135, 136, 162, 242, 269,
    459, 485, 512, 541, 542, 543, 568, 569, 570, 595, 596, 597, 620, 647, 649, 650, 676, 677,
    680, 681, 702, 706, 707, 708, 724, 725, 728,
)


def keep_mask(n_pos: int = GRID * GRID, excluded: Sequence[int] = ARTIFACT_POSITIONS) -> np.ndarray:
    m = np.ones(int(n_pos), bool)
    m[list(excluded)] = False
    return m


def kept_grid_positions(keep: np.ndarray, grid: int = GRID) -> np.ndarray:
    """(P_kept, 2) row and column of the kept positions."""
    pos = np.where(keep)[0]
    return np.stack([pos // grid, pos % grid], 1)


def preview_jpeg(image: Image.Image, size: int = 384, quality: int = 92) -> bytes:
    """JPEG of the image as the audit sees it: resized to ``size`` and compressed."""
    buf = io.BytesIO()
    image.convert("RGB").resize((size, size), Image.Resampling.BICUBIC).save(
        buf, format="JPEG", quality=quality
    )
    return buf.getvalue()


def preview(image: Image.Image, size: int = 384, quality: int = 92) -> Image.Image:
    """The image as the audit sees it: resized to ``size`` and JPEG-compressed."""
    with Image.open(io.BytesIO(preview_jpeg(image, size, quality))) as im:
        return im.convert("RGB")


def open_rgb(source: str | Path | bytes) -> Image.Image:
    """An image file, or the encoded bytes of one (as stored in the released Parquet files)."""
    with Image.open(io.BytesIO(source) if isinstance(source, bytes) else source) as im:
        return im.convert("RGB")


class SiglipEncoder:
    """SigLIP vision tower in bfloat16 (as the official IP-Adapter code)."""

    def __init__(self, model_id: str = "google/siglip-so400m-patch14-384", device: str = "cuda",
                 batch_size: int = 16, token_batch_size: int = 32):
        from transformers import AutoProcessor, SiglipVisionModel

        self.device, self.model_id = device, model_id
        self.batch_size = int(batch_size)              # pooled embeddings
        self.token_batch_size = int(token_batch_size)  # coverage tokens (bf16 results depend on the batch)
        self.model = SiglipVisionModel.from_pretrained(model_id).to(
            device, dtype=torch.bfloat16
        ).eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.keep = torch.from_numpy(keep_mask()).to(device)

    @torch.inference_mode()
    def _forward(self, images: list[Image.Image], hidden: bool):
        px = self.processor(images=images, return_tensors="pt").pixel_values
        return self.model(px.to(self.device, dtype=self.model.dtype), output_hidden_states=hidden)

    def _batches(self, images: Sequence[Image.Image | str | Path | bytes], size: int):
        for i in range(0, len(images), size):
            chunk = images[i:i + size]
            yield [x if isinstance(x, Image.Image) else open_rgb(x) for x in chunk]

    @torch.inference_mode()
    def pooled(self, images: Sequence[Image.Image | str | Path | bytes]) -> np.ndarray:
        """(N, 1152) float32 attention-pooled embeddings."""
        out = [self._forward(b, hidden=False).pooler_output.float().cpu()
               for b in self._batches(images, self.batch_size)]
        return torch.cat(out, 0).numpy()

    @torch.inference_mode()
    def tokens(self, images: Sequence[Image.Image | str | Path | bytes]) -> torch.Tensor:
        """(N, P_kept, 1152) float16 unit tokens of the last layer at the kept positions (on device)."""
        out = []
        for b in self._batches(images, self.token_batch_size):
            t = self._forward(b, hidden=False).last_hidden_state.float()[:, self.keep]
            out.append(torch.nn.functional.normalize(t, dim=-1).half())
        return torch.cat(out, 0)


class SiglipTextEncoder:
    """SigLIP text tower (full model in float32, ``padding="max_length"`` as published),
    used to rank library images by their similarity to the prompt."""

    def __init__(self, model_id: str = "google/siglip-so400m-patch14-384", device: str = "cuda"):
        from transformers import AutoModel, AutoProcessor

        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device).eval()

    @torch.inference_mode()
    def encode(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.processor(text=list(texts[i:i + batch_size]), padding="max_length",
                                 truncation=True, return_tensors="pt").to(self.device)
            out.append(self.model.get_text_features(**enc).float().cpu().numpy())
        return np.concatenate(out, 0).astype(np.float64)
