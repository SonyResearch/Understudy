"""Requests and outputs of ``scripts/generate.py``.

Prompts come from ``run.prompts``, or from ``run.prompts_file``: a text file with one prompt per
line, or a JSON Lines file with one request per line:

  prompt         required
  prompt_id      name of the request (default: p0000, p0001, ...)
  seeds          seeds of this request (default: run.seeds)
  reference      folder of its reference images below run.reference (default: ip_id)
  ip_id, group, construction, person   copied to the manifest for scripts/evaluate.py

``run.reference`` is a folder of reference images, or a folder with one such folder per IP. With a
text file or ``run.prompts``, every prompt uses the images in ``run.reference`` itself.

The output folder has ``images/<method>/``, the rows of each job in ``rows/`` and, from them,
``manifest.jsonl`` (the input of ``scripts/evaluate.py``). A restarted run skips finished requests.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from understudy.config import Config
from understudy.reference import image_paths

MANIFEST_KEYS = ("ip_id", "group", "construction", "person")


@dataclass
class Request:
    prompt: str
    prompt_id: str
    seeds: list[int]
    reference: str = ""                       # folder below run.reference ("": run.reference itself)
    extra: dict[str, Any] = field(default_factory=dict)


def read_jsonl(path: str | Path) -> list[dict]:
    """Rows of a JSON Lines file; a torn line of a killed run is skipped."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if line.strip():
                print(f"{path}: unreadable line skipped", flush=True)
    return rows


def shard_of(key: str, n: int) -> int:
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % max(int(n), 1)


def load_requests(cfg: Config) -> list[Request]:
    run = cfg.run
    if bool(run.prompts) == bool(run.prompts_file):
        raise ValueError("give either run.prompts or run.prompts_file")
    if run.prompts:
        rows = [{"prompt": p} for p in run.prompts]
    else:
        path = Path(run.prompts_file)
        if path.suffix == ".jsonl":
            rows = read_jsonl(path)
        else:
            lines = path.read_text(encoding="utf-8").splitlines()
            rows = [{"prompt": x.strip()} for x in lines if x.strip()]
    out = []
    for i, r in enumerate(rows):
        out.append(Request(
            prompt=r["prompt"], prompt_id=str(r.get("prompt_id", f"p{i:04d}")),
            seeds=[int(s) for s in r.get("seeds", run.seeds)],
            reference=str(r.get("reference", r.get("ip_id") or "")),
            extra={k: r[k] for k in MANIFEST_KEYS if r.get(k) is not None}))
    ids = [r.prompt_id for r in out]
    if len(set(ids)) != len(ids):
        raise ValueError("prompt_id values are not unique")
    if not all(r.seeds and len(set(r.seeds)) == len(r.seeds) for r in out):
        raise ValueError("every request needs seeds without repetition")
    return out


def reference_dir(root: str | Path, name: str) -> Path:
    """``<root>/<name>`` when it exists, otherwise ``root`` if it has images itself."""
    root = Path(root)
    if name and (root / name).is_dir():
        return root / name
    if name and root.is_dir() and any(p.is_dir() for p in root.iterdir()):
        raise FileNotFoundError(f"no folder {name!r} in {root}")
    return root


def file_stem(prompt_id: str, seed: int) -> str:
    """File name of an image; a prompt_id with other characters gets a hash to stay unique."""
    safe = re.sub(r"[^\w.-]+", "_", prompt_id)
    if safe != prompt_id:
        safe += "-" + hashlib.md5(prompt_id.encode()).hexdigest()[:8]
    return f"{safe}__seed{seed}"


def reference_key(paths: Sequence[Path]) -> str:
    """Hash of the reference images (names and features read from them are stored under it)."""
    h = hashlib.sha256()
    for p in paths:
        h.update(hashlib.sha256(Path(p).read_bytes()).digest())
    return h.hexdigest()[:16]


class Output:
    """Output folder of a run."""

    def __init__(self, cfg: Config):
        self.root = Path(cfg.run.out)
        self.rows_path = self.root / "rows" / f"shard{cfg.run.shard_index}of{cfg.run.num_shards}.jsonl"
        self.rows_path.parent.mkdir(parents=True, exist_ok=True)
        self._check_settings(cfg)

    def _check_settings(self, cfg: Config) -> None:
        """Refuse to mix images of different settings in one output folder."""
        d = cfg.to_dict()
        own = {k: v for k, v in d.items() if k not in ("run", "device", "build")}
        own["data"] = {k: v for k, v in own["data"].items() if k != "cache_dir"}
        own["run"] = {k: d["run"][k] for k in ("reference", "name", "method")}
        path = self.root / "settings.json"
        if path.is_file():
            if json.loads(path.read_text()) != own:
                raise SystemExit(f"{self.root} holds a run with other settings (settings.json); "
                                 "choose another run.out")
        else:
            _replace(path, json.dumps(own, indent=1))

    def rows(self) -> list[dict]:
        """Rows of every job (a later row replaces an earlier one of the same image)."""
        rows: dict[tuple, dict] = {}
        for f in sorted(self.rows_path.parent.glob("shard*.jsonl")):
            for r in read_jsonl(f):
                rows[(r["method"], r["prompt_id"], int(r["seed"]))] = r
        return list(rows.values())

    def done(self) -> set[tuple[str, str, int]]:
        return {(r["method"], r["prompt_id"], int(r["seed"])) for r in self.rows()
                if (self.root / r["image"]).is_file()}

    def save(self, method: str, req: Request, images: Sequence[Any], seeds: Sequence[int],
             logs: Sequence[dict] | None = None) -> None:
        d = Path("images") / method
        (self.root / d).mkdir(parents=True, exist_ok=True)
        lines = []
        for i, (im, seed) in enumerate(zip(images, seeds, strict=True)):
            name = d / f"{file_stem(req.prompt_id, seed)}.png"
            im.save(self.root / name)
            row = {"image": str(name), "method": method, "prompt_id": req.prompt_id, "seed": seed,
                   "prompt": req.prompt, **req.extra, **(logs[i] if logs else {})}
            lines.append(json.dumps(row, ensure_ascii=False) + "\n")
        old = self.rows_path.read_bytes() if self.rows_path.is_file() else b""
        torn = bool(old) and not old.endswith(b"\n")     # the last line of a killed run
        with self.rows_path.open("a", encoding="utf-8") as fh:
            fh.write(("\n" if torn else "") + "".join(lines))

    def write_manifest(self) -> Path:
        """``manifest.jsonl`` from the rows of every job so far."""
        rows = [r for r in self.rows() if (self.root / r["image"]).is_file()]
        rows.sort(key=lambda r: (r["method"], r["prompt_id"], int(r["seed"])))
        plain = {(r["prompt_id"], int(r["seed"])): r["image"] for r in rows if r["method"] == "vanilla"}
        for r in rows:
            v = plain.get((r["prompt_id"], int(r["seed"])))
            if v:
                r["vanilla_image"] = v
        path = self.root / "manifest.jsonl"
        _replace(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        return path

    def stored(self, kind: str, key: str) -> Any:
        """Name or features read from a reference set by an earlier job (None: not yet read)."""
        path = self.root / kind / f"{key}.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def store(self, kind: str, key: str, value: Any) -> None:
        path = self.root / kind / f"{key}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        _replace(path, json.dumps(value, ensure_ascii=False))


def _replace(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def reference_groups(requests: Sequence[Request], root: str) -> list[tuple[list[Path], list[Request]]]:
    """Requests grouped by their reference images, so that each set is prepared once."""
    groups: dict[str, list[Request]] = {}
    for r in requests:
        groups.setdefault(str(reference_dir(root, r.reference)), []).append(r)
    return [(image_paths(d), rs) for d, rs in groups.items()]
