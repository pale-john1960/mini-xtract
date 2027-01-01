"""Local web UI server (standard library only, binds to 127.0.0.1).

    python -m minixtract.web                # serve the UI and open a browser
    python -m minixtract.web --port 9000    # custom port
    python -m minixtract.web --download     # run the data download job, then serve
    python -m minixtract.web --train        # download + train, then serve

API (JSON): GET /api/status · POST /api/extract · POST /api/job/{download,train,verify} · POST /api/job/cancel ·
GET /api/job · GET /api/examples/<lang> · GET /api/results · POST /api/settings · POST /api/model/delete

The `model` field of /api/extract selects a model from `minixtract/models/` by id (file stem), "auto"
(latest trained, else heuristic) or "heuristic". Ids never resolve outside the models directory.
"""
from __future__ import annotations

import base64
import gzip
import ipaddress
import json
import re
import socket
import sys
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .. import __version__
from ..model import DEFAULT_MODEL_PATH, load_model
from . import models as model_registry
from . import settings as user_settings
from .jobs import JobManager

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent          # repository root (configs, training, benchmarks, examples)
SMOKE_MODEL = ROOT.parent / "models" / "smoke.json.gz"
MAX_BODY = 32 * 1024 * 1024
FETCH_UA = "Mozilla/5.0 (compatible; minixtract/" + __version__ + " +local web UI)"
_STDERR = sys.stderr            # captured at import: job consoles redirect sys.stderr, the access log must not leak into them
lang_names = {"en": "English", "fa": "فارسی", "ja": "日本語", "ar": "العربية", "zh": "中文", "ru": "Русский", "other": "—"}


def _importable(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:  # noqa: BLE001
        return False


def _private_host(host: str) -> bool:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return True
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return True
    return False


def fetch_url(url: str, timeout: int = 20, max_bytes: int = 5 * 1024 * 1024) -> tuple[bytes, str]:
    parts = urllib.parse.urlparse(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise ValueError("only http(s) URLs are supported")
    if _private_host(parts.hostname or ""):
        raise ValueError("blocked: the host resolves to a private or local address")
    req = urllib.request.Request(url, headers={"User-Agent": FETCH_UA, "Accept": "text/html,application/xhtml+xml,*/*;q=0.8"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        final = r.geturl()
        data = r.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError("page is larger than 5 MB")
    return data, final


def model_info() -> dict:
    trained = DEFAULT_MODEL_PATH if DEFAULT_MODEL_PATH.exists() else None
    smoke = SMOKE_MODEL if SMOKE_MODEL.exists() else None
    path = trained or smoke
    info = {"kind": "trained" if trained else ("smoke" if smoke else "heuristic"),
            "active": "trained" if trained else "heuristic", "smoke_available": smoke is not None,
            "path": str(path) if path else None,
            "file": ("minixtract/models/model.json.gz" if trained else "minixtract/models/smoke.json.gz") if path else None,
            "heads": {}, "created": None, "bytes": path.stat().st_size if path else 0}
    if path:
        try:
            m = load_model(str(path))
            if m:
                info["heads"] = {k: {"trees": len(h.trees), "features": len(h.names)} for k, h in m.heads.items()}
                info["created"] = m.meta.get("created")
                info["data"] = m.meta.get("data_dir")
        except Exception as e:  # noqa: BLE001
            info["error"] = str(e)
    return info


def data_info(cache_dir: Path) -> dict:
    info = {"cache_dir": str(cache_dir), "newsxlm": {}, "rss": {}, "bytes": 0}
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    try:
        from training.cache import Cache
        from training.newsxlm import label_counts
    except Exception:  # noqa: BLE001
        return info
    cache = Cache.shared(cache_dir)
    counts = label_counts(cache) if (cache_dir / "newsxlm").exists() else {}
    state = {}
    sp = cache_dir / "newsxlm" / "state.json"
    if sp.exists():
        try:
            state = json.loads(sp.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            state = {}
    info["newsxlm"] = {"pages": dict(counts), "traffic_mb": round(state.get("traffic_bytes", 0) / 1e6, 1),
                       "shards_done": len(state.get("done_shards", {}))}
    idx = cache_dir / "rss" / "index.jsonl"
    rss_pages = sum(1 for l in idx.read_text(encoding="utf-8").split("\n") if l.strip()) if idx.exists() else 0
    lp = cache_dir / "rss" / "labels.jsonl"
    rss_labels = sum(1 for l in lp.read_text(encoding="utf-8").split("\n") if l.strip()) if lp.exists() else 0
    nx_stored = cache.stats("newsxlm/")["stored_bytes"]
    rss_stored = cache.stats("rss/")["stored_bytes"]
    info["rss"] = {"pages": rss_pages, "labels": rss_labels, "stored_bytes": rss_stored}
    try:
        from training.benchmarks import label_counts as bench_counts

        info["bench"] = {"pages": bench_counts(cache_dir), "stored_bytes": cache.stats("bench/")["stored_bytes"]}
    except Exception:  # noqa: BLE001
        info["bench"] = {"pages": {}, "stored_bytes": 0}
    info["newsxlm"]["stored_bytes"] = nx_stored
    info["bytes"] = nx_stored + rss_stored
    return info


def evaluations_dir(cache_dir: Path) -> Path:
    return Path(cache_dir).parent / "evaluations"


def load_evaluation(cache_dir: Path, model_id: str) -> dict | None:
    p = evaluations_dir(cache_dir) / f"{model_id}.json"
    if not p.is_file() or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,80}", model_id):
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return {"created": data.get("created"), "rows": data.get("rows", []), "markdown": data.get("markdown")}


def latest_evaluation(cache_dir: Path) -> dict | None:
    d = evaluations_dir(cache_dir)
    best = None
    if d.is_dir():
        for p in d.glob("*.json"):
            ev = load_evaluation(cache_dir, p.stem)
            if ev and (best is None or (ev["created"] or "") > (best[1]["created"] or "")):
                best = (p.stem, ev)
    return {"id": best[0], **best[1]} if best else None


def status(cache_dir: Path, jobs: JobManager) -> dict:
    card = DEFAULT_MODEL_PATH.with_name("MODEL_CARD.md")
    results = REPO / "benchmarks" / "RESULTS.md"
    models = model_registry.list_models()
    for m in models:
        m["evaluation"] = load_evaluation(cache_dir, m["id"])
    return {
        "version": __version__,
        "model": model_info(),
        "models": models,
        "evaluation": latest_evaluation(cache_dir),
        "data": data_info(cache_dir),
        "settings": user_settings.public_view(cache_dir),
        "extras": {k: _importable(k) for k in ("lightgbm", "pandas", "pyarrow", "requests", "trafilatura", "readability")},
        "job": jobs.status(),
        "model_card": card.read_text(encoding="utf-8") if card.exists() else None,
        "results": results.read_text(encoding="utf-8") if results.exists() else None,
        "examples": {l: (REPO / "examples" / f"{l}.html").exists() for l in ("en", "fa", "ja")},
    }


def extract_request(body: dict, cache_dir: Path) -> dict:
    t0 = time.time()
    html = None
    final_url = body.get("url") or None
    fetched = False
    if body.get("html_b64"):
        html = base64.b64decode(body["html_b64"])
    elif body.get("html") is not None:
        html = body["html"]
        if not isinstance(html, bytes) and not html.lstrip().lower().startswith(("<", "\ufeff<", "<!doctype")):
            pass
    elif final_url:
        html, final_url = fetch_url(final_url)
        fetched = True
    else:
        raise ValueError("provide html, html_b64 or url")
    choice = body.get("model") or "auto"
    model, model_label = model_registry.resolve(choice)      # ValueError for unknown ids / path tricks
    from ..extract import extract

    result = extract(html, url=final_url, model=model, lang=body.get("lang") or None,
                     with_markdown=bool(body.get("markdown")), with_blocks=bool(body.get("blocks")))
    if result is None:
        raise ValueError("empty or unparsable HTML")
    result["fetchedUrl"] = final_url if fetched else None
    result["elapsedMs"] = int((time.time() - t0) * 1000)
    result["modelRequested"] = model_label
    result["modelFile"] = model if isinstance(model, str) else None
    return result


class Handler(BaseHTTPRequestHandler):
    server_version = "minixtract/" + __version__
    cache_dir: Path = Path("data/cache")
    jobs: JobManager = JobManager()
    quiet: bool = False

    def log_message(self, fmt, *args):  # terminal log only: never the UI's own API polling, never inside a job console
        if self.quiet or self.path.startswith("/api/"):
            return
        _STDERR.write("%s - %s\n" % (self.address_string(), fmt % args))

    # ---- helpers
    def _json(self, obj, status=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _file(self, path: Path, content_type: str, download_name: str | None = None):
        if not path.exists():
            self.send_error(404)
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            raise ValueError("request too large")
        raw = self.rfile.read(n) if n else b"{}"
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        return json.loads(raw.decode("utf-8"))

    # ---- routes
    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._file(ROOT / "index.html", "text/html; charset=utf-8")
        elif path == "/favicon.svg":
            self._file(ROOT / "favicon.svg", "image/svg+xml")
        elif path == "/api/status":
            self._json(status(self.cache_dir, self.jobs))
        elif path == "/api/job":
            self._json({"job": self.jobs.status()})
        elif path == "/api/results":
            p = REPO / "benchmarks" / "RESULTS.md"
            self._json({"markdown": p.read_text(encoding="utf-8") if p.exists() else None})
        elif path.startswith("/api/models/") and path.endswith("/file"):
            from . import models as model_registry

            model_id = path[len("/api/models/"):-len("/file")]
            if not model_registry.MODEL_ID.match(model_id) or not (model_registry.MODELS_DIR / f"{model_id}.json.gz").is_file():
                self.send_error(404)
                return
            self._file(model_registry.MODELS_DIR / f"{model_id}.json.gz", "application/gzip",
                       download_name=f"{model_id}.json.gz")
        elif path.startswith("/api/examples/"):
            lang = path.rsplit("/", 1)[-1].replace(".html", "")
            if lang not in ("en", "fa", "ja"):
                self.send_error(404)
                return
            self._file(REPO / "examples" / f"{lang}.html", "text/html; charset=utf-8")
        else:
            self.send_error(404)

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        try:
            if path == "/api/extract":
                self._json(extract_request(self._body(), self.cache_dir))
            elif path == "/api/job/cancel":
                ok = self.jobs.cancel()
                self._json({"cancelled": ok} if ok else {"error": "no running job"}, 200 if ok else 409)
            elif path == "/api/settings":
                self._json(user_settings.update(self.cache_dir, self._body()))
            elif path == "/api/model/delete":
                self._json(model_registry.delete((self._body() or {}).get("id")))
            elif path in ("/api/job/download", "/api/job/train", "/api/job/verify"):
                kind = path.rsplit("/", 1)[-1]
                from .tasks import make_task

                self._json({"job": self.jobs.start(kind, make_task(kind, self.cache_dir, self.jobs))})
            elif path == "/api/job/evaluate":
                from .tasks import make_task

                model, label = model_registry.resolve((self._body() or {}).get("model"))
                if not isinstance(model, str):
                    raise ValueError("choose an installed model to test")
                self._json({"job": self.jobs.start("evaluate", make_task("evaluate", self.cache_dir, self.jobs,
                                                                         {"model": model, "id": label}))})
            else:
                self.send_error(404)
        except RuntimeError as e:
            self._json({"error": str(e)}, 409)
        except Exception as e:  # noqa: BLE001
            self._json({"error": f"{type(e).__name__}: {e}"}, 400)


def serve(host="127.0.0.1", port=8765, open_browser=True, cache_dir="data/cache", quiet=False) -> int:
    Handler.cache_dir = Path(cache_dir)
    Handler.jobs = JobManager(Path(cache_dir).parent / "jobs")
    Handler.quiet = quiet
    try:
        httpd = ThreadingHTTPServer((host, port), Handler)
    except OSError as e:
        print(f"could not bind {host}:{port} ({e}); trying the next port")
        httpd = ThreadingHTTPServer((host, port + 1), Handler)
    url = f"http://{host}:{httpd.server_address[1]}/"
    print(f"mini-xtract {__version__} — UI: {url}  (Ctrl+C to stop)")
    if open_browser:
        import webbrowser

        threading_timer = __import__("threading").Timer(0.5, lambda: webbrowser.open(url))
        threading_timer.daemon = True
        threading_timer.start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    return 0
