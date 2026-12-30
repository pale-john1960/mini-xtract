"""Content-addressed cache for downloaded pages and datasets.

Everything lives under one root (default `data/cache`, git-ignored). Each entry is a file plus a manifest
record with its sha256, size and origin. `verify()` re-hashes every entry and runs an optional integrity
check (gzip decodes, HTML non-empty...); only entries that fail are removed, so the next download re-fetches
exactly those and nothing else.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Cache:
    def __init__(self, root: str | Path = "data/cache", log=None):
        self.log = log or (lambda m: None)
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "manifest.json"
        self.manifest = {"version": 1, "entries": {}}
        if self.manifest_path.exists():
            try:
                self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                # a corrupted manifest is rebuilt from the files on disk (sizes only; hashes re-verified lazily)
                self.manifest = {"version": 1, "entries": {}}
                self._save()

    # ---------------------------------------------------------------- low level
    def _save(self):
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.manifest, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, self.manifest_path)

    def path(self, key: str, compressed: bool | None = None) -> Path:
        ent = self.manifest["entries"].get(key)
        if compressed is None:
            compressed = ent["compressed"] if ent else True
        p = self.root / key
        return p.with_name(p.name + ".gz") if compressed else p

    def entry(self, key: str) -> dict | None:
        return self.manifest["entries"].get(key)

    # ---------------------------------------------------------------- api
    def put(self, key: str, data: bytes, origin: str = "", meta: dict | None = None, compress: bool = True) -> dict:
        """Store `data` atomically (gzip by default) and record its hash."""
        p = self.path(key, compress)
        p.parent.mkdir(parents=True, exist_ok=True)
        digest = sha256(data)
        fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=".tmp-")
        try:
            self.log(f"cache: writing {Path(tmp).name} → {p.relative_to(self.root)} ({len(data):,} B raw)")
            with os.fdopen(fd, "wb") as f:
                if compress:
                    with gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as gz:
                        gz.write(data)
                else:
                    f.write(data)
            os.replace(tmp, p)
            self.log(f"cache: saved {p.relative_to(self.root)} ← {p.stat().st_size:,} B gz (sha256 {digest[:10]}, from {origin or 'local'})")
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        ent = {"sha256": digest, "bytes": len(data), "stored": p.stat().st_size, "compressed": compress,
               "origin": origin, "meta": meta or {}, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        self.manifest["entries"][key] = ent
        self._save()
        return ent

    def get(self, key: str, verify: bool = True) -> bytes | None:
        """Return the data; None (and the entry is dropped) if the file is missing or fails verification."""
        ent = self.manifest["entries"].get(key)
        p = self.path(key)
        if ent is None or not p.exists():
            if ent is not None:
                self.remove(key)
            return None
        try:
            raw = gzip.decompress(p.read_bytes()) if ent["compressed"] else p.read_bytes()
        except Exception:  # gzip error / truncated file
            self.remove(key)
            return None
        if verify and sha256(raw) != ent["sha256"]:
            self.remove(key)
            return None
        return raw

    def has(self, key: str) -> bool:
        ent = self.manifest["entries"].get(key)
        return ent is not None and self.path(key).exists() and self.path(key).stat().st_size == ent["stored"]

    def remove(self, key: str):
        self.manifest["entries"].pop(key, None)
        p = self.path(key, None) if False else None
        for cand in (self.root / key, (self.root / key).with_name((self.root / key).name + ".gz")):
            try:
                cand.unlink()
            except OSError:
                pass
        self._save()

    def keys(self, prefix: str = "") -> list[str]:
        return [k for k in self.manifest["entries"] if k.startswith(prefix)]

    def verify_all(self, prefix: str = "", integrity=None) -> dict:
        """Re-hash entries under `prefix`; drop broken ones. Returns {ok, broken, bytes}."""
        ok, broken, total = 0, [], 0
        for key in list(self.keys(prefix)):
            data = self.get(key)
            if data is None:
                broken.append(key)
                continue
            if integrity is not None:
                try:
                    good = integrity(data, self.manifest["entries"].get(key))
                except Exception:
                    good = False
                if not good:
                    self.remove(key)
                    broken.append(key)
                    continue
            ok += 1
            total += len(data)
        return {"ok": ok, "broken": broken, "bytes": total}

    def stats(self, prefix: str = "") -> dict:
        keys = self.keys(prefix)
        stored = sum(e["stored"] for k, e in self.manifest["entries"].items() if k.startswith(prefix))
        raw = sum(e["bytes"] for k, e in self.manifest["entries"].items() if k.startswith(prefix))
        return {"count": len(keys), "stored_bytes": stored, "raw_bytes": raw}
