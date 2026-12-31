"""User settings for the web UI, stored next to the data directory (`data/settings.json`, git-ignored).

Currently: `hf_token` — a Hugging Face access token used only for the NewsXLM download. It is never logged
in full and never leaves the machine except as a bearer header to huggingface.co.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

TOKEN_RE = re.compile(r"^[A-Za-z0-9_\-]{8,200}$")


def settings_path(cache_dir: Path) -> Path:
    return Path(cache_dir).parent / "settings.json"


def load(cache_dir: Path) -> dict:
    p = settings_path(cache_dir)
    try:
        data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except (OSError, json.JSONDecodeError):
        data = {}
    return data if isinstance(data, dict) else {}


def hf_token(cache_dir: Path) -> str | None:
    """Token from the settings file, else the HF_TOKEN environment variable."""
    tok = (load(cache_dir).get("hf_token") or "").strip()
    return tok or os.environ.get("HF_TOKEN") or None


def update(cache_dir: Path, changes: dict) -> dict:
    """Validate and merge a partial update; returns the public view (never the token itself)."""
    data = load(cache_dir)
    if "hf_token" in changes:
        tok = (changes["hf_token"] or "").strip()
        if tok and not TOKEN_RE.match(tok):
            raise ValueError("a Hugging Face token looks like 'hf_…' (letters, digits, _ and - only)")
        if tok:
            data["hf_token"] = tok
        else:
            data.pop("hf_token", None)
    p = settings_path(cache_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.chmod(tmp, 0o600)
    tmp.replace(p)
    return public_view(cache_dir)


def public_view(cache_dir: Path) -> dict:
    tok = hf_token(cache_dir)
    source = "settings" if (load(cache_dir).get("hf_token") or "").strip() else ("environment HF_TOKEN" if tok else None)
    return {"hf_token_set": bool(tok), "hf_token_masked": (tok[:5] + "…" + tok[-3:]) if tok else None,
            "hf_token_source": source, "file": str(settings_path(cache_dir))}
