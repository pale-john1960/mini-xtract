"""Model registry for the web UI: every `minixtract/models/*.json.gz` is selectable by its file stem.

    model.json.gz                 latest trained model (written by every training run)
    model-YYYYMMDD-HHMMSS.json.gz timestamped copy of a training run (kept so older runs stay selectable)
    smoke.json.gz                 small bundled model

Only names matching MODEL_ID may be requested, and they resolve inside MODELS_DIR — never to an arbitrary path.
"""
from __future__ import annotations

import re
from pathlib import Path

from ..model import load_model

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
LATEST = "model"


def kind_of(stem: str) -> str:
    if stem == "smoke":
        return "smoke"
    if stem == LATEST or re.match(r"^model-\d{8}-\d{6}$", stem):
        return "trained"
    return "custom"


def id_of(path: Path) -> str:
    """`model-20261231-101500.json.gz` -> `model-20261231-101500` (Path.stem would keep the `.json`)."""
    return path.name[:-len(".json.gz")] if path.name.endswith(".json.gz") else path.stem


def describe(path: Path) -> dict:
    stem = id_of(path)
    info = {"id": stem, "kind": kind_of(stem), "file": f"minixtract/models/{path.name}", "path": str(path),
            "bytes": path.stat().st_size, "created": None, "heads": {}, "metrics": {}, "latest": stem == LATEST}
    try:
        m = load_model(str(path))
        if m:
            info["heads"] = {k: {"trees": len(h.trees), "features": len(h.names)} for k, h in m.heads.items()}
            info["created"] = m.meta.get("created")
            info["metrics"] = m.meta.get("metrics") or {}
    except Exception as e:  # noqa: BLE001
        info["error"] = str(e)
    return info


def list_models() -> list[dict]:
    """Latest trained model first, then timestamped copies newest-first, then custom files, then the smoke model."""
    out = [describe(p) for p in MODELS_DIR.glob("*.json.gz")]
    by_created = lambda m: m["created"] or ""  # noqa: E731
    groups = ([m for m in out if m["latest"]]
              + sorted((m for m in out if m["kind"] == "trained" and not m["latest"]), key=by_created, reverse=True)
              + sorted((m for m in out if m["kind"] == "custom"), key=by_created, reverse=True)
              + [m for m in out if m["kind"] == "smoke"])
    return groups


def resolve(choice: str | None) -> tuple[object, str]:
    """(model argument for extract(), label). `None` = library default, `False` = heuristic only."""
    choice = (choice or "auto").strip()
    if choice in ("", "auto"):
        return None, "auto"
    if choice == "heuristic":
        return False, "heuristic"
    if not MODEL_ID.match(choice):
        raise ValueError("unknown model")
    p = MODELS_DIR / f"{choice}.json.gz"
    if not p.is_file() or p.resolve().parent != MODELS_DIR.resolve():
        raise ValueError(f"model '{choice}' is not installed")
    return str(p), choice


def delete(model_id: str) -> dict:
    """Remove a timestamped training copy (never the latest model or the smoke model)."""
    if not re.match(r"^model-\d{8}-\d{6}$", model_id or ""):
        raise ValueError("only timestamped training copies (model-YYYYMMDD-HHMMSS) can be deleted")
    p = MODELS_DIR / f"{model_id}.json.gz"
    if not p.is_file():
        raise ValueError(f"model '{model_id}' is not installed")
    removed = [p.name]
    p.unlink()
    for extra in (MODELS_DIR / f"{model_id}.card.md", MODELS_DIR / f"{model_id}_MODEL_CARD.md"):
        if extra.exists():
            extra.unlink()
            removed.append(extra.name)
    return {"removed": removed}
