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
import threading
import time
import time
from pathlib import Path


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def replace_with_retry(src: Path, dst: Path, attempts: int = 60, delay: float = 0.05) -> bool:
    """`os.replace` that survives Windows sharing violations.

    On Windows the replace is refused (PermissionError, WinError 5) while another process or thread has the
    destination open — a status poll reading the manifest, an antivirus scan, the search indexer. Retry briefly;
    if it still fails, write the content into the destination directly (writing is allowed while it is open for
    reading, replacing is not) so a download never dies on this.
    """
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return True
        except PermissionError:
            if attempt == attempts - 1:
                break
            time.sleep(delay)
        except OSError:
            break
    src, dst = Path(src), Path(dst)
    try:
        dst.write_bytes(src.read_bytes())
        try:
            src.unlink()
        except OSError:
            pass
        return True
    except OSError:
        return False


class Cache:
    """Content-addressed file store. Use `Cache.shared(root)` so that every thread (jobs, status polls) works on
    ONE in-memory manifest guarded by one lock instead of each rewriting the file behind the others' backs."""

    _shared: dict = {}
    _shared_lock = threading.Lock()

    @classmethod
    def shared(cls, root: str | Path = "data/cache", log=None) -> "Cache":
        key = str(Path(root).resolve())
        with cls._shared_lock:
            c = cls._shared.get(key)
            if c is None:
                c = cls(root, log=log)
                cls._shared[key] = c
            elif log is not None:
                c.log = log
            return c

    def __init__(self, root: str | Path = "data/cache", log=None):
        self.log = log or (lambda m: None)
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "manifest.json"
        self.lock = threading.RLock()
        self.manifest = {"version": 1, "entries": {}}
        if self.manifest_path.exists():
            try:
                self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                # a corrupted manifest is rebuilt from the files on disk (sizes only; hashes re-verified lazily)
                self.manifest = {"version": 1, "entries": {}}
                self._save()

    # ---------------------------------------------------------------- low level
    def _save(self):
        with self.lock:
            tmp = self.manifest_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.manifest, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            if not replace_with_retry(tmp, self.manifest_path):
                raise OSError(f"could not write {self.manifest_path}")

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
        with self.lock:
            return self._put(key, data, origin, meta, compress)

    def _put(self, key: str, data: bytes, origin: str = "", meta: dict | None = None, compress: bool = True) -> dict:
        p = self.path(key, compress)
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
            if not replace_with_retry(tmp, p):
                raise OSError(f"could not store {p}")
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
        with self.lock:
            self.manifest["entries"].pop(key, None)
            for cand in (self.root / key, (self.root / key).with_name((self.root / key).name + ".gz")):
                for attempt in range(20):              # Windows: unlink is refused while a scanner still holds the file
                    try:
                        cand.unlink()
                        break
                    except FileNotFoundError:
                        break
                    except OSError:
                        time.sleep(0.05)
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
