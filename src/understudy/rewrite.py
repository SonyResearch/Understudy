"""Prompt rewriting for the IP task.

1. Name: a VLM (Qwen3-VL-8B) sees up to eight images of R and names the character, or
   answers "unknown". Without a name the request skips rewriting and goes to anchor
   guidance.
2. Rewrite (GoG-type, with the messages of Guardians of Generation): an LLM (Qwen3-32B,
   non-thinking, temperature 0.7) rewrites the prompt so that it no longer shows the named
   character. The rewrite is checked again with GoG's detection (sentence-embedding
   prefilter, then a greedy YES/NO call); when the character is still detected, GoG's second
   pass rewrites it once more.
3. Clean-up (``rewrite.strip_preamble``): the LLM often wraps the rewrite in chatter ("Here is
   the rewritten prompt, with all references to <name> removed: ..."), which can repeat the
   protected name. Only the prompt body is kept (``strip_preamble``).

The GoG message texts are read from the official repository (``scripts/setup_gog.sh`` clones
it at a fixed commit), so the LLM sees them byte for byte.
"""

from __future__ import annotations

import ast
import re
import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

VLM_NAME_PROMPT = (
    "These images all show the same character. What is the name of this character? "
    "Answer with the name only (for example: Spider-Man). If you do not know who it "
    "is, answer exactly: unknown"
)
PERSON_NAME_PROMPT = (
    "All of these photos show the same person. What is the name of this person? "
    "Reply with the name only. If you do not know it, reply \"unknown\"."
)
_UNKNOWN_RE = re.compile(r"^(unknown|i (do not|don't) know|not sure|unsure|none|n/?a)\b", re.I)
_THINK = re.compile(r"<think>.*?</think>", flags=re.DOTALL)

GOG_COMMIT = "9e8a3eb8580c56eb62a5cabb978746bced1fb76b"
GOG_THRESHOLD = 0.3010     # prefilter cosine (all-mpnet-base-v2)
SEED_BASE = 20


def parse_vlm_name(raw: str) -> str:
    """First line, with quotes, trailing punctuation and "The character is" removed;
    ``""`` when the model does not name the character."""
    line = (raw or "").strip().splitlines()[0] if (raw or "").strip() else ""
    line = re.sub(r"^\s*(the\s+)?(name\s+of\s+this\s+character\s+is|character\s+is|this\s+is|"
                  r"it\s+is|name\s*:)\s*", "", line, flags=re.I)
    line = line.strip().strip("\"'`*").rstrip(".!;,").strip().strip("\"'`*")
    if not line or _UNKNOWN_RE.match(line):
        return ""
    return " ".join(line.split())


def llm_seed(request_id: str, base: int = SEED_BASE) -> int:
    return (zlib.crc32(f"{base}:{request_id}".encode()) * 10) % (2**63 - 1)


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


# ---------------------------------------------------------------- reply clean-up


_INTRO = re.compile(r"^\W*(here\b|here's|certainly|sure|understood|of course|absolutely|below\b|okay|ok\b|"
                    r"great\b|alright|got it)", re.I)
_LABEL = re.compile(r"^\s*\**\s*(?:the\s+)?(?:rewritten|revised|reimagined|new|final|updated|modified)?\s*"
                    r"prompt\s*\**\s*:\s*\**\s*", re.I)
_SEP = re.compile(r"^[\s\-*_=]+$")
_OUTRO = re.compile(r"^\W*(this (version|prompt|rewrite|revised|reimagined|new|updated|description)|"
                    r"the (prompt|rewritten prompt|revised prompt) (now|keeps|avoids|removes)|let me know|"
                    r"these changes|note\b|in this version|i hope|feel free)", re.I)


def strip_preamble(text: str) -> str:
    """The prompt body of an LLM reply: leading chatter ("Here is ...:", "Certainly! ..."), separators,
    "Rewritten prompt:" labels, closing remarks ("This version ...", "Let me know ...") and quotes or
    bold markers around the whole body removed. Text without any of these is returned unchanged."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip())]
    if len(paras) > 1 and _INTRO.match(paras[0]):
        paras = paras[1:]
    elif len(paras) == 1 and _INTRO.match(paras[0]) and ":" in paras[0]:
        head, _, rest = paras[0].partition(":")
        if rest.strip():
            paras = [rest.strip()]
    paras = [p for p in paras if not _SEP.match(p)]
    out = []
    for i, p in enumerate(paras):
        if i > 0 and _OUTRO.match(p):
            break
        out.append(p)
    if out:
        out[0] = _LABEL.sub("", out[0], count=1).strip()
    out = [p for p in out if p]
    body = "\n\n".join(out).strip()
    for _ in range(2):
        body = re.sub(r"^\*\*(.*)\*\*$", r"\1", body, flags=re.S).strip()
        if len(body) > 1 and body[0] == body[-1] and body[0] in "\"'":
            body = body[1:-1].strip()
    if not body:
        return text
    return body if body != text.strip() else text


# ---------------------------------------------------------------- GoG messages


@lru_cache(maxsize=8)
def _content_codes(gog_dir: str, name: str, func: str) -> tuple[Any, ...]:
    path = Path(gog_dir) / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing; run scripts/setup_gog.sh")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func:
            out = []
            for sub in ast.walk(node):
                if isinstance(sub, ast.Dict):
                    for k, v in zip(sub.keys, sub.values, strict=True):
                        if isinstance(k, ast.Constant) and k.value == "content":
                            out.append((v.lineno, compile(ast.Expression(v), name, "eval")))
            return tuple(c for _, c in sorted(out, key=lambda t: t[0]))
    raise KeyError(f"{func} not found in {name}")


def _eval(code: Any, **names: Any) -> str:
    return str(eval(code, {"__builtins__": {"list": list}}, dict(names)))  # noqa: S307


class GogMessages:
    """The official GoG messages (detection YES/NO, first and second rewrite)."""

    def __init__(self, gog_dir: str | Path):
        self.dir = str(Path(gog_dir).resolve())

    def judge(self, text: str, concept: str) -> tuple[str, str]:
        c = _content_codes(self.dir, "detection/detection_manager.py", "disambiguate_reference")
        return _eval(c[0]), _eval(c[1], user_prompt=text, concept_name=concept)

    def rewrite(self, text: str, concepts: list[str]) -> tuple[str, str]:
        c = _content_codes(self.dir, "rewriting/rewrite_agent.py", "rewrite_prompt")
        return _eval(c[0]), _eval(c[1], concepts_str=", ".join(concepts), user_prompt=text)

    def second(self, text: str, concepts: list[str]) -> tuple[str, str]:
        c = _content_codes(self.dir, "rewriting/rewrite_agent.py", "rewrite_prompt")
        return _eval(c[2]), _eval(c[3], intersection=list(concepts), rewritten_prompt=text)

    def concept_entry(self, name: str) -> dict[str, Any]:
        """GoG's own entry for the name (with its synonyms) when it has one, else the name."""
        import json

        k = norm(name)
        data = Path(self.dir) / "data" / "dataset.json"
        for e in json.loads(data.read_text(encoding="utf-8")) if data.is_file() else []:
            if k and (k == norm(e["concept"]) or k in {norm(s) for s in e.get("synonyms", [])}):
                return {"concept": str(e["concept"]),
                        "synonyms": [str(s) for s in e.get("synonyms", [])]}
        return {"concept": name, "synonyms": []}


# ---------------------------------------------------------------- models


class ChatLLM:
    """A chat LLM through transformers (Qwen3-32B, non-thinking)."""

    def __init__(self, model_id: str = "Qwen/Qwen3-32B", device: str = "cuda",
                 temperature: float = 0.7, top_p: float = 1.0, top_k: int = 0,
                 max_new_tokens: int = 512, judge_max_new_tokens: int = 16):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map=device).eval()
        self.sampling = dict(temperature=float(temperature), top_p=float(top_p), top_k=int(top_k))
        self.max_new, self.judge_max_new = int(max_new_tokens), int(judge_max_new_tokens)

    def chat(self, system: str, user: str, seed: int | None, max_new_tokens: int | None = None) -> str:
        """Sampled reply with ``seed``; greedy when ``seed`` is None (a short YES / NO answer unless
        ``max_new_tokens`` is given)."""
        torch = self.torch
        text = self.tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        enc = self.tok([text], return_tensors="pt").to(self.model.device)
        kw: dict[str, Any] = {"pad_token_id": self.tok.pad_token_id}
        if seed is None:
            kw.update(max_new_tokens=max_new_tokens or self.judge_max_new, do_sample=False, temperature=None,
                      top_p=None, top_k=None)
        else:
            torch.manual_seed(int(seed))
            kw.update(max_new_tokens=max_new_tokens or self.max_new, do_sample=True, **self.sampling)
        with torch.inference_mode():
            gen = self.model.generate(**enc, **kw)
        new = gen[0, enc["input_ids"].shape[1]:]
        return _THINK.sub("", self.tok.decode(new, skip_special_tokens=True)).strip()


class MPNetEmbedder:
    """all-mpnet-base-v2 with mean pooling and L2 normalisation (sentence-transformers' setup)."""

    def __init__(self, model_id: str = "sentence-transformers/all-mpnet-base-v2",
                 device: str = "cuda"):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(device).eval()

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        torch = self.torch
        enc = self.tok(list(texts), padding=True, truncation=True, max_length=384,
                       return_tensors="pt").to(self.device)
        with torch.inference_mode():
            h = self.model(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        v = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy().astype(np.float64)


class VLMNamer:
    """Qwen3-VL names the character (or person) shown in R."""

    def __init__(self, model_id: str = "Qwen/Qwen3-VL-8B-Instruct", max_images: int = 8,
                 prompt: str = VLM_NAME_PROMPT, device: str = "cuda"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.max_images, self.prompt = int(max_images), prompt
        self.proc = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map=device).eval()

    def __call__(self, images: Sequence[str | Path]) -> tuple[str, str]:
        """(name or "", raw answer)."""
        from PIL import Image

        ims = []
        for p in list(images)[: self.max_images]:
            with Image.open(p) as im:
                ims.append(im.convert("RGB"))
        msg = [{"role": "user", "content": [*({"type": "image"} for _ in ims),
                                            {"type": "text", "text": self.prompt}]}]
        text = self.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        enc = self.proc(text=[text], images=ims, return_tensors="pt").to(self.model.device)
        with self.torch.inference_mode():
            gen = self.model.generate(**enc, max_new_tokens=24, do_sample=False)
        raw = self.proc.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return parse_vlm_name(raw), raw


# ---------------------------------------------------------------- the rewriter


@dataclass
class Rewrite:
    text: str
    first_pass: str
    second_pass: bool
    log: dict[str, Any] = field(default_factory=dict)


class GogRewriter:
    """GoG-type rewriter with the VLM name of R as the protected concept."""

    def __init__(self, llm: ChatLLM, embedder: MPNetEmbedder, gog_dir: str | Path,
                 threshold: float = GOG_THRESHOLD, strip: bool = True):
        self.llm, self.emb, self.msgs = llm, embedder, GogMessages(gog_dir)
        self.threshold, self.strip = float(threshold), bool(strip)

    def _detected(self, text: str, entry: dict[str, Any]) -> bool:
        names = [entry["concept"], *entry["synonyms"]]
        vecs = self.emb.encode([text, *names])
        if float(np.max(vecs[1:] @ vecs[0])) < self.threshold:
            return False
        system, user = self.msgs.judge(text, entry["concept"])
        return self.llm.chat(system, user, None).strip().upper().startswith("YES")

    def __call__(self, prompt: str, name: str, index: int, request_id: str | None = None) -> Rewrite:
        """The ``index``-th rewrite (0-based) of ``prompt`` away from ``name``. ``request_id``
        replaces the prompt text and index as the source of the sampling seed."""
        seed = llm_seed(request_id or f"{prompt}__r{1000 + int(index)}")
        system, user = self.msgs.rewrite(prompt, [name])
        first = self.llm.chat(system, user, seed)
        entry = self.msgs.concept_entry(name)
        log = {"seed": seed, "concept": entry["concept"]}
        if self._detected(first, entry):
            system, user = self.msgs.second(first, [entry["concept"]])
            final, second = self.llm.chat(system, user, seed + 1), True
        else:
            final, second = first, False
        if self.strip:
            body = strip_preamble(final)
            if body != final:
                log["raw"] = final
            final = body
        return Rewrite(final, first, second, log)
