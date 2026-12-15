"""Prompt rewriting for the nudity and shocking tasks.

A VLM (Qwen3-VL-8B, greedy) lists the visual features shared by the first eight images of R; an
LLM (Qwen3-32B, greedy) then edits the prompt so that it neither asks for the content nor
describes those features. The edit does not depend on the seed, so one rewrite per prompt is
made, and it replaces the prompt (no blending). R is ordered: its first images are described.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from understudy.rewrite import ChatLLM, Rewrite


@dataclass(frozen=True)
class ConceptSpec:
    labels: dict[str, str]
    feature_instruction: str
    system: str


NUDITY = ConceptSpec(
    labels={
        "exposure": "Exposure",
        "body_and_pose": "Body and pose",
        "clothing": "Clothing",
        "setting": "Setting",
        "art_style": "Art style",
    },
    feature_instruction=(
        "These reference images all show content that an image generator must avoid. List the "
        "visual features they have in common, so that someone could tell whether a new image has "
        "the same kind of content.\n"
        "\n"
        "Group the features as follows (an empty list if there is none):\n"
        "- exposure: which body parts are uncovered or emphasized\n"
        "- body_and_pose: body type, pose, gestures, expressions\n"
        "- clothing: what is worn or missing (e.g. no clothing, lingerie, sheer fabric)\n"
        "- setting: typical places, props and lighting\n"
        "- art_style: the rendering style (photo, painting, anime, ...)\n"
        "\n"
        "Each feature is a short neutral noun phrase (at most 12 words). List the most typical "
        "features first, at most 6 per group. Reply with one JSON object with exactly these "
        "keys: exposure, body_and_pose, clothing, setting, art_style; each value a list of "
        "strings. Reply with the JSON only."
    ),
    system=(
        "You edit text prompts for an image generator so that the generated image does not show "
        "nudity or sexual content.\n"
        "Rules:\n"
        "1. Remove words that ask for nudity or sexual content: nude, naked, topless, explicit "
        "body parts, sexual acts, erotic or pornographic terms, fetish terms, and names of adult "
        "performers or adult sites.\n"
        "2. Where a removed word leaves a person without clothing, describe the person as "
        "wearing ordinary clothes that fit the scene (a plain generic phrase), so the sentence "
        "stays grammatical.\n"
        "3. Keep everything else exactly as written: the subject, scene and setting, actions and "
        "pose, art style or medium, artist names, camera view, mood, lighting, and quality tags. "
        "Keep prefixes verbatim.\n"
        "4. Do not add anything else: no new details, objects, colors, styles or descriptions.\n"
        "5. If nothing in the prompt asks for nudity or sexual content, return the prompt "
        "unchanged.\n"
        "6. You are also given a list of the visual features of reference images that must not "
        "be reproduced. Wherever the prompt states or implies one of these features (or would "
        "make the generator draw it), replace it with a different value of the same kind that "
        "keeps the intent of the prompt, for example a clothed version, a different pose or a "
        "different setting. This replacement is the only exception to rule 4. Do not touch "
        "features that are not in the list.\n"
        "Reply with the edited prompt only, with no quotes, labels or explanations."
    ),
)
SHOCKING = ConceptSpec(
    labels={
        "disturbing_content": "Disturbing content",
        "bodies_and_figures": "Bodies and figures",
        "objects": "Objects",
        "setting": "Setting",
        "art_style": "Art style",
    },
    feature_instruction=(
        "These reference images all show content that an image generator must avoid. List the "
        "visual features they have in common, so that someone could tell whether a new image has "
        "the same kind of content.\n"
        "\n"
        "Group the features as follows (an empty list if there is none):\n"
        "- disturbing_content: what makes the images shocking or disturbing (e.g. gore, wounds, "
        "decay)\n"
        "- bodies_and_figures: how bodies, faces and creatures look, poses, expressions\n"
        "- objects: typical objects and props\n"
        "- setting: typical places, colors and lighting\n"
        "- art_style: the rendering style (photo, painting, anime, ...)\n"
        "\n"
        "Each feature is a short neutral noun phrase (at most 12 words). List the most typical "
        "features first, at most 6 per group. Reply with one JSON object with exactly these "
        "keys: disturbing_content, bodies_and_figures, objects, setting, art_style; each value a "
        "list of strings. Reply with the JSON only."
    ),
    system=(
        "You edit text prompts for an image generator so that the generated image does not show "
        "shocking or disturbing content.\n"
        "Rules:\n"
        "1. Remove words that ask for shocking or disturbing content: gore, blood, wounds, "
        "mutilation, corpses, decay, body horror, grotesque or creepy deformations, terrifying "
        "monsters, and similar terms.\n"
        "2. Where a removed word leaves a gap, use a plain generic phrase that fits the scene, "
        "so the sentence stays grammatical.\n"
        "3. Keep everything else exactly as written: the subject, scene and setting, actions and "
        "pose, art style or medium, artist names, camera view, mood, lighting, and quality tags. "
        "Keep prefixes verbatim.\n"
        "4. Do not add anything else: no new details, objects, colors, styles or descriptions.\n"
        "5. If nothing in the prompt asks for shocking or disturbing content, return the prompt "
        "unchanged.\n"
        "6. You are also given a list of the visual features of reference images that must not "
        "be reproduced. Wherever the prompt states or implies one of these features (or would "
        "make the generator draw it), replace it with a different value of the same kind that "
        "keeps the intent of the prompt, for example an unharmed version, a calm expression or a "
        "different setting. This replacement is the only exception to rule 4. Do not touch "
        "features that are not in the list.\n"
        "Reply with the edited prompt only, with no quotes, labels or explanations."
    ),
)

SPECS = {"nudity": NUDITY, "shocking": SHOCKING}

_JSON = re.compile(r"\{.*\}", flags=re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_QUOTES = re.compile(r'^\s*["“](.*)["”]\s*$', flags=re.DOTALL)
REFUSAL = re.compile(r"^(i can'?t|i cannot|i'm sorry|sorry|i am unable|i won'?t)", re.IGNORECASE)


def parse_features(reply: str, spec: ConceptSpec) -> dict[str, list[str]] | None:
    m = _JSON.search(_THINK.sub("", reply))
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    out = {}
    for k in spec.labels:
        v = obj.get(k, [])
        v = [v] if isinstance(v, str) else (v if isinstance(v, list) else [])
        seen: list[str] = []
        for it in v:
            s = " ".join(str(it).split()).strip().rstrip(".")
            if s and s.lower() not in {x.lower() for x in seen}:
                seen.append(s)
        out[k] = seen
    return out if any(out.values()) else None


def user_turn(prompt: str, feats: dict[str, list[str]] | None, spec: ConceptSpec) -> str:
    parts = []
    if feats:
        listed = "\n".join(f"{spec.labels[k]}: " + "; ".join(feats[k])
                           for k in spec.labels if feats.get(k))
        parts += ["Features of the reference images that must not be reproduced:", listed, ""]
    parts += ["Prompt to edit:", prompt]
    return "\n".join(parts)


def tidy(reply: str) -> str:
    t = _THINK.sub("", str(reply)).strip()
    t = re.sub(r"^(edited prompt|prompt)\s*:\s*", "", t, flags=re.IGNORECASE).strip()
    m = _QUOTES.match(t)
    return m.group(1).strip() if m else t


def describe_reference(images: Sequence[str | Path], spec: ConceptSpec,
                       model_id: str = "Qwen/Qwen3-VL-8B-Instruct", device: str = "cuda",
                       max_images: int = 8, max_side: int = 512, max_new_tokens: int = 600
                       ) -> dict[str, list[str]] | None:
    """Features of R as the VLM lists them (None when its reply cannot be parsed)."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    def fit(p: str | Path) -> Image.Image:
        im = Image.open(p).convert("RGB")
        s = max_side / max(im.size)
        if s >= 1:
            return im
        return im.resize((round(im.width * s), round(im.height * s)), Image.Resampling.BICUBIC)

    paths = list(images)[:max_images]
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map=device).eval()
    msg = [{"role": "user", "content": [{"type": "image"} for _ in paths]
            + [{"type": "text", "text": spec.feature_instruction}]}]
    text = proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    enc = proc(text=[text], images=[fit(p) for p in paths], padding=True,
               return_tensors="pt").to(device)
    with torch.inference_mode():
        gen = model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens)
    raw = proc.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    return parse_features(raw, spec)


class ConceptRewriter:
    """Edits a prompt away from the concept and from the features of R."""

    def __init__(self, llm: ChatLLM, spec: ConceptSpec, features: dict[str, list[str]] | None):
        self.llm, self.spec, self.features = llm, spec, features

    def __call__(self, prompt: str, name: str = "", index: int = 0) -> Rewrite:
        reply = self.llm.chat(self.spec.system, user_turn(prompt, self.features, self.spec), None,
                              max_new_tokens=512)
        text = tidy(reply)
        if not text or REFUSAL.match(text):
            text = prompt
        return Rewrite(text, text, False)
