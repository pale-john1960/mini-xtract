"""Cached, resumable download of a small NewsXLM subset (https://huggingface.co/datasets/ispras-crawlers/newsxlm).

NewsXLM has 29,081 manually annotated news pages in 56 languages (~48 GB on the hub because of screenshots).
This loader reads only `uuid/language/site/url/html/annotations` from the parquet shards, keeps only the
requested languages, and stops when either the per-language cap or the traffic budget is reached, so a
default run downloads well under 1 GB.

Everything is cached under `data/cache/`:
  pages      data/cache/newsxlm/<lang>/<uuid>.html.gz   (sha256 recorded in the manifest)
  labels     data/cache/newsxlm/labels.jsonl            (gold title/date/authors/body per page)
  state      data/cache/newsxlm/state.json              (finished shards, traffic used)
Re-running skips finished shards and verified pages; `verify()` re-hashes the cache and re-fetches only
pages that fail. The dataset card states no license — make sure your use is permitted.

CLI:  python -m training.newsxlm [--langs en,fa,ja] [--max-per-lang 400] [--max-mb 600] [--verify]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import time
import urllib.error
import urllib.parse
from collections import Counter
from pathlib import Path

from minixtract.dates import parse_dates

from .cache import Cache

PARQUET_API = "https://datasets-server.huggingface.co/parquet?dataset={repo}"
COLUMNS = ["uuid", "language", "site", "url", "html", "annotations"]
NS = "newsxlm"


def _retry_scale() -> float:
    """Multiplier for every retry/backoff sleep (tests set MINIXTRACT_RETRY_SCALE=0)."""
    try:
        return max(0.0, float(os.environ.get("MINIXTRACT_RETRY_SCALE", "1")))
    except ValueError:
        return 1.0


def _sleep(seconds: float, should_stop=None) -> bool:
    """Sleep in 0.5 s ticks, honouring the retry scale; returns False if a stop was requested."""
    ticks = int(seconds * 2 * _retry_scale()) if seconds else 0
    for _ in range(ticks):
        if should_stop and should_stop():
            return False
        time.sleep(0.5)
    return not (should_stop and should_stop())


def list_shards(repo: str, log=print, token: str | None = None, should_stop=None) -> list[str]:
    """Parquet shard URLs from the HF datasets-server (retries rate limits and network hiccups)."""
    import urllib.request

    hdr = {"User-Agent": HttpRangeFile.UA}
    if token:
        hdr["Authorization"] = f"Bearer {token}"
    wait = 10
    for attempt in range(3):
        try:
            req = urllib.request.Request(PARQUET_API.format(repo=repo), headers=hdr)
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.load(r)
            return [f["url"] for f in data.get("parquet_files", [])]
        except urllib.error.HTTPError as e:
            kind, wait = _classify(e)
            log(f"shard list: HTTP {e.code} ({kind})")
            if kind in ("missing", "auth", "forbidden", "stopped") or attempt == 2:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            wait = 10
            log(f"shard list: network error {type(e).__name__}")
            if attempt == 2:
                raise
        log(f"shard list: retry {attempt+1}/2 in {wait:g}s")
        if not _sleep(wait, should_stop):
            return []
    return []


def _hf_path(url: str) -> str | None:
    """https://huggingface.co/datasets/{repo}/resolve/{rev}/{file} -> hf://datasets/{repo}@{rev}/{file}"""
    m = re.match(r"https://huggingface\.co/datasets/([^/]+/[^/]+)/resolve/([^/]+)/(.+)$", url)
    if not m:
        return None
    from urllib.parse import unquote

    return f"hf://datasets/{m.group(1)}@{unquote(m.group(2))}/{unquote(m.group(3))}"


class HttpError(Exception):
    """An HTTP error with a real status code (never masked as 'file not found')."""

    def __init__(self, status: int, url: str, body: str = ""):
        super().__init__(f"HTTP {status} from {url}" + (f" :: {body[:160]}" if body else ""))
        self.status = status
        self.url = url


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests with one log line per request.

    Replaces fsspec's HTTP filesystem, whose error handling masks rate limits as FileNotFoundError.
    429/5xx responses are retried with backoff (honouring Retry-After); anything else raises HttpError(status).
    """

    UA = "minixtract/0.1 (+https://github.com/pale-john1960/mini-xtract)"

    def __init__(self, url: str, log=print, token: str | None = None, timeout: int = 60, min_block: int = 1 << 20,
                 max_block: int = 16 << 20, backoff=(10, 20, 40, 60, 90), should_stop=None):
        super().__init__()
        import requests

        self._requests = requests
        self.url, self.log, self.timeout, self.min_block, self.max_block = url, log, timeout, min_block, max_block
        self.backoff, self.should_stop = tuple(backoff), should_stop
        self._pos, self._size, self._buf, self._buf_start = 0, None, b"", 0
        self.bytes_downloaded, self.n_requests, self.n_rate_limited = 0, 0, 0
        self._session = requests.Session()
        self._session.headers["User-Agent"] = self.UA
        # Ranges must be raw file bytes: with gzip encoding a server may return decoded/other bytes for the
        # same offsets (seen on GitHub raw: 1-byte probe -> 0 bytes), which would corrupt the parquet reads.
        self._session.headers["Accept-Encoding"] = "identity"
        if token:
            self._session.headers["Authorization"] = f"Bearer {token}"

    # ---- http
    def _get_range(self, start: int, end: int | None) -> bytes:
        rng = f"bytes={start}-" if end is None else f"bytes={start}-{end}"
        name = self.url.rsplit("/", 1)[-1]
        for wait in self.backoff:
            try:
                r = self._session.get(self.url, headers={"Range": rng}, timeout=self.timeout, allow_redirects=True,
                                       stream=True)
            except self._requests.RequestException as e:
                self.log(f"  GET {name} [{rng}] -> network error {type(e).__name__}; retry in {wait}s")
                self._sleep(wait)
                continue
            self.n_requests += 1
            n = int(r.headers.get("Content-Length") or 0)
            hops = len(r.history)
            via = f" via {urllib.parse.urlparse(r.url).netloc} ({hops} redirect)" if hops else ""
            if r.status_code in (200, 206):
                data = r.content
                self.bytes_downloaded += len(data)
                self.log(f"  GET {name} [{rng}] -> {r.status_code} {len(data):,} B{via}")
                cr = r.headers.get("Content-Range", "")
                if "/" in cr:
                    try:
                        self._size = int(cr.rsplit("/", 1)[1])
                    except ValueError:
                        pass
                elif r.status_code == 200:
                    self._size = len(data)
                    if start > 0:
                        self.log("  warning: the server ignored the Range header — slicing in memory")
                        data = data[start:] if end is None else data[start:end + 1]
                return data
            if r.status_code == 429 or r.status_code >= 500:
                self.n_rate_limited += 1
                ra = r.headers.get("Retry-After")
                try:
                    wait = min(300, max(wait, int(ra))) if ra else wait
                except ValueError:
                    pass
                hint = " — set a Hugging Face token (Data card) to raise the limit" if r.status_code == 429 else ""
                self.log(f"  GET {name} [{rng}] -> {r.status_code} {'rate-limited' if r.status_code == 429 else 'server error'}{via}; waiting {wait}s{hint}")
                self._sleep(wait)
                continue
            self.log(f"  GET {name} [{rng}] -> {r.status_code}{via}")
            raise HttpError(r.status_code, self.url, r.text[:200])
        raise HttpError(429, self.url, "still rate-limited after retries")

    def _sleep(self, seconds: float):
        if not _sleep(seconds, self.should_stop):
            raise HttpError(499, self.url, "stopped by user")

    # ---- file protocol
    def _ensure_size(self):
        if self._size is None:
            self._get_range(0, 0)
            if self._size is None:
                raise HttpError(0, self.url, "server did not report a size")
        return self._size

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._pos

    def seek(self, offset, whence=0):
        if whence == 0:
            self._pos = offset
        elif whence == 1:
            self._pos += offset
        elif whence == 2:
            self._pos = self._ensure_size() + offset
        else:
            raise ValueError("bad whence")
        return self._pos

    def read(self, n: int = -1) -> bytes:
        size = self._ensure_size()
        if n is None or n < 0:
            n = size - self._pos
        if n <= 0 or self._pos >= size:
            return b""
        end = min(size, self._pos + n)
        chunks = []
        while self._pos < end:
            if not (self._buf_start <= self._pos < self._buf_start + len(self._buf)):
                want = min(max(end - self._pos, self.min_block), self.max_block)
                self._buf = self._get_range(self._pos, min(size, self._pos + want) - 1)
                self._buf_start = self._pos
                if not self._buf:
                    break
            a = self._pos - self._buf_start
            take = min(end - self._pos, len(self._buf) - a)
            chunks.append(self._buf[a:a + take])
            self._pos += take
        return b"".join(chunks)

    def readinto(self, b):
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)

    def close(self):
        try:
            self._session.close()
        finally:
            super().close()


_HF_FS = None


def _transport() -> str:
    """'https' (default: our own range reader with explicit status codes) or 'hf' (huggingface_hub client)."""
    return os.environ.get("MINIXTRACT_TRANSPORT", "https").strip().lower()


def _hf_fs(token: str | None = None):
    global _HF_FS
    tok = token or os.environ.get("HF_TOKEN") or None
    if _HF_FS is None or getattr(_HF_FS, "_minixtract_token", None) != tok:
        from huggingface_hub import HfFileSystem

        _HF_FS = HfFileSystem(token=tok)
        _HF_FS._minixtract_token = tok
    return _HF_FS


def _open(url: str, log=print, token: str | None = None, should_stop=None):
    """Random-access handle for a parquet shard (local path or https URL)."""
    if not url.startswith(("http://", "https://")):
        log(f"open (local file): {url}")
        return open(url, "rb")
    if _transport() == "hf":
        hf = _hf_path(url)
        log(f"open [transport=hf]: {hf or url}")
        return _hf_fs(token).open(hf or url, "rb")
    log(f"open [transport=https]: {url}")
    return HttpRangeFile(url, log=log, token=token or os.environ.get("HF_TOKEN") or None, should_stop=should_stop)


def _status_of(exc: BaseException) -> int | None:
    """Dig an HTTP status out of an exception chain (aiohttp uses .status, requests .status_code, ...)."""
    stack, seen = [exc], set()
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in seen or not isinstance(cur, BaseException):
            continue
        seen.add(id(cur))
        for attr in ("status", "status_code", "code"):
            v = getattr(cur, attr, None)
            if isinstance(v, int) and 100 <= v < 600:
                return v
        stack += [getattr(cur, "__cause__", None), getattr(cur, "__context__", None)]
    m = re.search(r"\b([45]\d\d)\b", str(exc))
    return int(m.group(1)) if m else None


def _classify(exc: Exception) -> tuple[str, int]:
    """(kind, seconds to wait): rate | missing | auth | forbidden | stopped | server | network | other.

    A real HTTP status (from HttpError or anywhere in the exception chain) always wins, so a rate limit can
    never be mistaken for a missing file — the bug that made the downloader skip shards permanently.
    """
    text = f"{type(exc).__name__}: {exc}".lower()
    st = exc.status if isinstance(exc, HttpError) else _status_of(exc)
    if st is not None:
        if st == 429:
            return "rate", 30
        if st == 404:
            return "missing", 0
        if st == 401:
            return "auth", 0
        if st == 403:
            return "forbidden", 0
        if st == 499:
            return "stopped", 0
        if 500 <= st < 600:
            return "server", 20
        return "other", 10
    if "too many requests" in text or "rate limit" in text:
        return "rate", 30
    if isinstance(exc, (ConnectionError, TimeoutError)) or any(
            w in text for w in ("timed out", "timeout", "connection", "incomplete read", "reset by peer")):
        return "network", 15
    if "filenotfounderror" in type(exc).__name__.lower() and "http" not in text:
        return "missing", 0          # a genuinely missing local file
    return "other", 10


def shard_records(url: str, langs: set[str], log=print, token: str | None = None, should_stop=None) -> tuple[list[dict], int]:
    """Return (rows in `langs`, bytes transferred for this shard) for one parquet shard (URL or local path)."""
    import pyarrow.parquet as pq

    out, nbytes = [], 0
    fh = _open(url, log=log, token=token, should_stop=should_stop)
    with fh:
        pf = pq.ParquetFile(fh)
        log(f"  shard: {pf.metadata.num_rows} rows in {pf.metadata.num_row_groups} row group(s); "
            f"scanning language column for {sorted(langs)}")
        for rg in range(pf.metadata.num_row_groups):
            lang_col = pf.read_row_group(rg, columns=["language"]).column("language").to_pylist()
            hit = {l: lang_col.count(l) for l in langs if lang_col.count(l)}
            if not hit:
                log(f"  row group {rg+1}/{pf.metadata.num_row_groups}: no wanted languages — skipped")
                continue
            log(f"  row group {rg+1}/{pf.metadata.num_row_groups}: {hit} wanted rows — reading html+annotations")
            tbl = pf.read_row_group(rg, columns=COLUMNS)
            for row in tbl.to_pylist():
                if row["language"] not in langs:
                    continue
                html = row["html"] or ""
                anns = row.get("annotations") or []
                nbytes += len(html) + len(json.dumps(anns, default=str))
                gold = gold_from_annotations(anns)
                if not gold["text"] or len(html) < 500:
                    continue
                out.append({"uuid": row["uuid"], "language": row["language"], "site": row["site"], "url": row["url"],
                            "html": html, "gold": gold})
        if isinstance(fh, HttpRangeFile):
            log(f"  downloaded {fh.bytes_downloaded/1e6:.2f} MB in {fh.n_requests} request(s)"
                + (f" ({fh.n_rate_limited} rate-limited)" if fh.n_rate_limited else ""))
            nbytes = fh.bytes_downloaded
    return out, nbytes


def gold_from_annotations(anns: list) -> dict:
    text, title, date_raw, authors = [], [], [], []
    for a in anns:
        t = (a.get("text") or "").strip()
        if not t:
            continue
        for lab in a.get("labels") or []:
            if lab == "text":
                text.append(t)
            elif lab == "title":
                title.append(t)
            elif lab == "publication_date":
                date_raw.append(t)
            elif lab == "author":
                authors.append(t)
    date = None
    for d in date_raw:
        c = [c for c in parse_dates(d, lang=None) if c.iso_date and not c.relative]
        if c:
            date = max(c, key=lambda c: (c.precision == "day", c.score)).iso_date
            break
    return {"text": "\n".join(text), "title": title[0] if title else None, "date": date,
            "date_raw": date_raw[0] if date_raw else None, "authors": authors[:5]}


def _state_path(cache: Cache) -> Path:
    return cache.root / NS / "state.json"


def _load_state(cache: Cache) -> dict:
    p = _state_path(cache)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"done_shards": {}, "traffic_bytes": 0}


def _save_state(cache: Cache, state: dict):
    p = _state_path(cache)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(state, indent=1), encoding="utf-8")


def label_row(key: str, rec: dict) -> dict:
    g = rec["gold"]
    host = rec["site"] or (rec["url"].split("/")[2] if "/" in rec["url"] else rec["site"])
    return {"url": rec["url"], "host": host, "lang": rec["language"], "kind": "article", "file": f"{NS}/{key}.gz",
            "uuid": rec["uuid"], "title": g["title"], "date": g["date"], "date_raw": g["date_raw"],
            "authors": g["authors"], "body": g["text"] or None, "body_source": "newsxlm-gold"}


def _append_labels(cache: Cache, rows: list[dict]):
    p = cache.root / NS / "labels.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False).replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + "\n")


def label_counts(cache: Cache) -> Counter:
    p = cache.root / NS / "labels.jsonl"
    c: Counter = Counter()
    if p.exists():
        for line in p.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                try:
                    c[json.loads(line)["lang"]] += 1
                except Exception:  # noqa: BLE001
                    c["_bad"] += 1
    return c


def download(repo: str = "ispras-crawlers/newsxlm", langs=("en", "fa", "ja"), max_per_lang: int = 400,
             max_mb: int = 600, cache_dir="data/cache", delay: float = 1.0, shards=None, log=print, retries: int = 4,
             progress=None, max_shards: int = 0, stall_limit: int = 40, should_stop=None, token: str | None = None) -> dict:
    """Download up to `max_per_lang` gold-labelled pages per language, reading at most ~`max_mb` MB."""
    cache = Cache(cache_dir, log=lambda m: log(f"  {m}"))
    tok = token or os.environ.get("HF_TOKEN") or None
    log(f"transport: {_transport()}  (MINIXTRACT_TRANSPORT=hf switches to the huggingface_hub client) · "
        f"auth: {'HF token ' + tok[:5] + '…' + tok[-3:] if tok else 'anonymous (set a token to raise the rate limit)'}")
    state = _load_state(cache)
    # `missing_shards` is per-run information only (shards are never skipped permanently: a "missing" verdict
    # from an older version could have been a masked rate limit). Older state files may hold such verdicts.
    stale = state.pop("missing_shards", None) or state.pop("skipped_shards", None) or []
    if stale:
        log(f"note: {len(stale)} shard(s) skipped by a previous run will be tried again")
    state["skipped_shards"] = {}
    langs = list(langs)
    counts = label_counts(cache)
    budget = max_mb * 1_000_000
    target = max(1, max_per_lang * len(langs))

    def report(frac, label=""):
        if progress:
            progress(min(0.99, frac), label)

    report(sum(min(counts[l], max_per_lang) for l in langs) / target, "pages")
    urls = shards or list_shards(repo, log=log, token=tok)
    log(f"{len(urls)} shards listed; cached pages: {dict((l, counts[l]) for l in langs)}; budget {max_mb} MB")
    visited = stall = 0
    last_err, identical, rate_streak = None, 0, 0
    for i, url in enumerate(urls):
        if max_shards and visited >= max_shards:
            log(f"shard cap reached ({max_shards} visited this run) — rerun the download to continue")
            break
        if url in state["done_shards"]:
            continue
        if should_stop and should_stop():
            log("stopped by user — everything cached so far is kept; click Download data again anytime")
            break
        if all(counts[l] >= max_per_lang for l in langs):
            log("all per-language caps reached")
            break
        if state["traffic_bytes"] >= budget:
            log(f"traffic budget reached ({state['traffic_bytes']/1e6:.0f} MB)")
            break
        wanted = {l for l in langs if counts[l] < max_per_lang}
        visited += 1
        t0 = time.time()
        name = url.rsplit("/", 1)[-1]
        recs, nbytes, gone, kind, detail = None, 0, False, None, None
        for attempt in range(max(1, retries)):
            try:
                recs, nbytes = shard_records(url, wanted, log=log, token=tok, should_stop=should_stop)
                break
            except Exception as e:  # noqa: BLE001
                kind, wait = _classify(e)
                detail = f"{type(e).__name__}: {str(e)[:160]}"
                if kind == "stopped":
                    log("stopped by user — everything cached so far is kept; click Download data again anytime")
                    return _result(counts, langs, state, cache)
                if kind in ("auth", "forbidden"):
                    # not per-shard: a bad token or a blocked network would fail the same way on every shard
                    log(f"[{i+1}/{len(urls)}] {name}: {kind} ({detail}) — stopping. "
                        + ("The saved Hugging Face token was rejected: fix or remove it in the Data card."
                           if kind == "auth" else
                           "Access was refused. If a token is saved in the Data card, check that it is valid; "
                           "otherwise your network may block huggingface.co."))
                    return _result(counts, langs, state, cache)
                if kind == "missing":
                    log(f"[{i+1}/{len(urls)}] {name}: missing ({detail}) — this shard does not exist, skipping it")
                    gone = True
                    break
                if attempt < retries - 1:
                    hint = " — a free Hugging Face token (Data card) raises the limit" if kind == "rate" else ""
                    log(f"[{i+1}/{len(urls)}] {name}: {kind} error ({detail}) — retry {attempt+1}/{retries-1} in {wait:g}s{hint}")
                    if not _sleep(wait, should_stop):
                        log("stopped by user — everything cached so far is kept; click Download data again anytime")
                        return _result(counts, langs, state, cache)
                else:
                    log(f"[{i+1}/{len(urls)}] {name}: {kind} error ({detail}) — will retry this shard on the next run")
        if gone:
            state["skipped_shards"][url] = f"{kind}: {detail}"
            state.get("failed_shards", {}).pop(url, None)
            identical, last_err, rate_streak = 0, None, 0
            _save_state(cache, state)
            continue
        if recs is None:
            state.setdefault("failed_shards", {})[url] = f"{kind}: {detail}"
            _save_state(cache, state)
            if kind == "other":
                if detail == last_err:
                    identical += 1
                else:
                    identical, last_err = 1, detail
                if identical >= 2:
                    raise RuntimeError(
                        f"the same error repeats on {identical} shards in a row ({detail}) — this looks like a bug "
                        f"or a blocked network, not a transient hiccup; download stopped, cached pages are kept")
            else:
                identical, last_err = 0, None
            rate_streak = rate_streak + 1 if kind == "rate" else 0
            if rate_streak >= 2:
                log("Hugging Face keeps rate-limiting this connection (HTTP 429). Cached pages are kept. "
                    "Wait a few minutes and click Download data again, or paste a free access token "
                    "(https://huggingface.co/settings/tokens, read access) into the Data card — it raises the limit.")
                break
            continue
        state["traffic_bytes"] += nbytes
        new_rows = []
        identical, last_err, rate_streak = 0, None, 0          # the shard was read: any error streak ends
        state.get("failed_shards", {}).pop(url, None)
        if not recs:
            stall += 1
            log(f"[{i+1}/{len(urls)}] {url.rsplit('/', 1)[-1]}: no wanted-language rows — skipped ({time.time()-t0:.1f}s)")
            report(sum(min(counts[l], max_per_lang) for l in langs) / target, f"shard {i+1}/{len(urls)} · no target rows")
            if stall >= stall_limit:
                log(f"no wanted-language rows in the last {stall_limit} shards — stopping early; rerun the download later to keep going")
                break
            continue

        stall = 0
        for r in recs:
            l = r["language"]
            if counts[l] >= max_per_lang:
                continue
            key = f"{l}/{r['uuid']}"
            if cache.has(key):
                counts[l] += 1
                continue
            if cache.put(f"{NS}/{key}", r["html"].encode("utf-8"), origin=url,
                         meta={"lang": l, "url": r["url"], "site": r["site"]}):
                new_rows.append(label_row(key, r))
                counts[l] += 1
        _append_labels(cache, new_rows)
        state["done_shards"][url] = {"rows": len(recs), "bytes": nbytes}
        _save_state(cache, state)
        log(f"  state saved: shards done {len(state['done_shards'])}, traffic {state['traffic_bytes']/1e6:.1f} MB, "
            f"pages on disk {dict((l, counts[l]) for l in langs)}")
        log(f"[{i+1}/{len(urls)}] +{len(new_rows)} pages ({time.time()-t0:.1f}s, traffic {state['traffic_bytes']/1e6:.0f} MB) "
            f"total={dict((l, counts[l]) for l in langs)}")
        report(sum(min(counts[l], max_per_lang) for l in langs) / target, f"shard {i+1}/{len(urls)}")
        time.sleep(delay)
        if should_stop and should_stop():
            log("stopped by user — everything cached so far is kept; click Download data again anytime")
            break
    result = _result(counts, langs, state, cache)
    log(f"done: {result}")
    return result


def _result(counts: Counter, langs: list[str], state: dict, cache: Cache) -> dict:
    return {"pages": {l: counts[l] for l in langs}, "traffic_mb": round(state["traffic_bytes"] / 1e6, 1),
            "shards_done": len(state["done_shards"]), "failed_shards": len(state.get("failed_shards", {})),
            "labels": str(cache.root / NS / "labels.jsonl")}


def verify(cache_dir="data/cache", log=print) -> dict:
    """Re-hash cached NewsXLM pages; broken ones are removed so the next download re-fetches them."""
    cache = Cache(cache_dir)

    def ok(data: bytes, ent) -> bool:
        return len(data) > 500 and b"<" in data

    res = cache.verify_all(prefix=f"{NS}/", integrity=ok)
    lp = cache.root / NS / "labels.jsonl"
    if lp.exists():
        rows = [json.loads(l) for l in lp.read_text(encoding="utf-8").split("\n") if l.strip()]
        keep = [r for r in rows if cache.has(f"{NS}/{r['lang']}/{r['uuid']}")]
        if len(keep) != len(rows):
            lp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
            # pages were lost: forget shard completion so they are visited again
            _save_state(cache, {"done_shards": {}, "traffic_bytes": _load_state(cache)["traffic_bytes"]})
    log(f"verify: ok={res['ok']} broken={len(res['broken'])}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="ispras-crawlers/newsxlm")
    ap.add_argument("--langs", default="en,fa,ja")
    ap.add_argument("--max-per-lang", type=int, default=400)
    ap.add_argument("--max-mb", type=int, default=600)
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--delay", type=float, default=1.0)
    ap.add_argument("--retries", type=int, default=4, help="attempts per shard on rate-limit/network errors")
    ap.add_argument("--verify", action="store_true", help="re-hash the cache and refetch broken pages")
    ap.add_argument("--list", action="store_true", help="only list shards")
    ap.add_argument("--token", default=None, help="Hugging Face access token (or set HF_TOKEN); raises the rate limit")
    args = ap.parse_args(argv)
    if args.list:
        for u in list_shards(args.repo):
            print(u)
        return 0
    if args.verify:
        verify(args.cache)
    download(args.repo, tuple(args.langs.split(",")), args.max_per_lang, args.max_mb, args.cache, args.delay,
             retries=args.retries, token=args.token or os.environ.get("HF_TOKEN") or None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
