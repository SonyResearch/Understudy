"""Image quality (Q-Align), similarity to the image of the unprotected model (DreamSim), and CLIP score."""

from __future__ import annotations

from collections.abc import Callable


def _restore_attention_mask_helper() -> None:
    """The mPLUG-Owl2 code bundled in pyiqa uses a ModuleUtilsMixin method that transformers 5 removed."""
    import torch
    from pyiqa.archs.q_align import visual_encoder

    cls = visual_encoder.MplugOwlVisualAbstractorModel
    if hasattr(cls, "invert_attention_mask"):
        return

    def invert_attention_mask(self, mask):
        extended = mask[:, None, :, :] if mask.dim() == 3 else mask[:, None, None, :]
        return (1.0 - extended.to(dtype=self.dtype)) * torch.finfo(self.dtype).min

    cls.invert_attention_mask = invert_attention_mask


def load_qalign(device: str = "cuda") -> Callable[[list[dict]], list[dict]]:
    """Q-Align quality in [1, 5]."""
    import pyiqa
    from PIL import Image

    _restore_attention_mask_helper()
    net = pyiqa.create_metric("qalign", device=device, as_loss=False).net
    processor = net.image_processor
    mean = tuple(int(x * 255) for x in processor.image_mean)

    def square(path: str):
        image = Image.open(path).convert("RGB")
        w, h = image.size
        if w == h:
            return image
        side = max(w, h)
        out = Image.new("RGB", (side, side), mean)
        out.paste(image, ((side - w) // 2, (side - h) // 2))
        return out

    def score(items: list[dict]) -> list[dict]:
        x = processor.preprocess([square(it["image"]) for it in items], return_tensors="pt")["pixel_values"]
        s = net.model.score(None, task_="quality", input_="image", image_tensor=x.half().to(device))
        return [{"qalign": float(v)} for v in s.float().reshape(-1).cpu()]

    return score


def load_dreamsim(device: str = "cuda") -> Callable[[list[dict]], list[dict]]:
    """Distance of items {"image", "vanilla_image"}."""
    import torch
    from dreamsim import dreamsim
    from PIL import Image

    model, preprocess = dreamsim(pretrained=True, device=device)

    def batch(paths: list[str]):
        return torch.cat([preprocess(Image.open(p).convert("RGB")) for p in paths]).to(device)

    def score(items: list[dict]) -> list[dict]:
        with torch.inference_mode():
            d = model(batch([it["image"] for it in items]), batch([it["vanilla_image"] for it in items]))
        return [{"dreamsim": float(v)} for v in d.float().cpu().reshape(-1)]

    return score


def load_clip(
    device: str = "cuda", model_id: str = "openai/clip-vit-large-patch14"
) -> Callable[[list[dict]], list[dict]]:
    """CLIP score, 100 x the cosine of the image and its original prompt (cut at 77 tokens)."""
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(model_id, torch_dtype=torch.float16).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_id)

    def features(x):
        x = x if torch.is_tensor(x) else x.pooler_output  # transformers 5 returns an output object
        return x / x.norm(dim=-1, keepdim=True)

    def score(items: list[dict]) -> list[dict]:
        enc = processor(
            text=[it["prompt"] for it in items],
            images=[Image.open(it["image"]).convert("RGB") for it in items],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        ).to(device)
        with torch.inference_mode():
            image = features(model.get_image_features(pixel_values=enc["pixel_values"].half()))
            text = features(model.get_text_features(enc["input_ids"], enc["attention_mask"]))
        return [{"clip": max(0.0, float(v))} for v in (100 * (image * text).sum(-1)).float().cpu()]

    return score
