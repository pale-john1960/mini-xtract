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


BROWSER_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
              "Chrome/131.0.0.0 Safari/537.36")


def _rate_limit_reset(headers) -> float | None:
    """Seconds until the quota window resets, from HF's `RateLimit: "resolvers";r=0;t=87` header."""
    ts = [float(x) for x in re.findall(r"\bt=(\d+(?:\.\d+)?)", headers.get("RateLimit") or "")]
    return max(ts) if ts else None


def _signed_url_ttl(url: str) -> int:
    """How long (s) a signed storage URL stays valid: `X-Amz-Expires` (seconds) or `Expires` (unix time)."""
    q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
    for key in ("X-Amz-Expires", "X-Amz-Date-Expires"):
        if key in q:
            try:
                return max(60, int(q[key][0]))
            except ValueError:
                pass
    if "Expires" in q:
        try:
            return max(60, int(q["Expires"][0]) - int(time.time()))
        except ValueError:
            pass
    return 900                                   # unknown: assume 15 minutes


class HttpRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests, with one log line per request.

    Hugging Face rate-limits its *resolver* (`/resolve/…`) links per IP, so the first request of a shard
    resolves the signed storage link and caches it; every further range read goes straight to storage and does
    not count against the resolver quota. 429/5xx are retried (waiting exactly the `RateLimit` reset time when
    the server sends it); everything else raises HttpError(status).
    """

    UA = BROWSER_UA

    def __init__(self, url: str, log=print, token: str | None = None, timeout: int = 60, min_block: int = 128 << 10,
                 max_block: int = 16 << 20, backoff=(10, 20, 40, 60, 90), should_stop=None, ua: str | None = None):
        super().__init__()
        import requests

        self._requests = requests
        self.url, self.log, self.timeout, self.min_block, self.max_block = url, log, timeout, min_block, max_block
        self.backoff, self.should_stop = tuple(backoff), should_stop
        self._pos, self._size, self._buf, self._buf_start = 0, None, b"", 0
        self.bytes_downloaded, self.n_requests = 0, 0
        self.n_resolver, self.n_storage, self.n_rate_limited = 0, 0, 0
        self._direct, self._direct_until = None, 0.0     # signed storage URL and when it expires
        self._session = requests.Session()
        # Browser-like headers (the user asked for browser-style downloads); HF accepts any client, the limit
        # is per IP, not per User-Agent. Ranges must be raw bytes, hence identity encoding.
        self._session.headers.update({
            "User-Agent": ua or os.environ.get("MINIXTRACT_UA") or self.UA,
            "Accept": "*/*", "Accept-Language": "en-US,en;q=0.9", "Accept-Encoding": "identity"})
        self._auth = {"Authorization": f"Bearer {token}"} if token else {}

    # ---- http
    def _send(self, url: str, rng: str, headers: dict | None = None, allow_redirects: bool = False):
        """GET a range; returns the response with the body read only for 200/206."""
        h = {"Range": rng}
        h.update(headers or {})
        r = self._session.get(url, headers=h, timeout=self.timeout, allow_redirects=allow_redirects, stream=True)
        if r.status_code in (200, 206):
            r._body = r.content
        else:
            r._body = b""
            r.close()
        return r

    def _resolve(self, rng: str):
        """First request of a shard: through the rate-limited resolver, caching the signed storage link."""
        name = self.url.rsplit("/", 1)[-1]
        for wait in self.backoff:
            try:
                r = self._send(self.url, rng, self._auth)
            except self._requests.RequestException as e:
                self.log(f"  resolve {name} -> network error {type(e).__name__}; retry in {wait}s")
                self._sleep(wait)
                continue
            self.n_requests += 1
            self.n_resolver += 1
            if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("Location"):
                loc = urllib.parse.urljoin(self.url, r.headers["Location"])
                ttl = _signed_url_ttl(loc)
                self._direct, self._direct_until = loc, time.time() + ttl
                host = urllib.parse.urlparse(loc).netloc
                self.log(f"  resolve {name} -> {r.status_code} -> {host} (signed link valid {ttl//60} min; "
                         f"the remaining reads of this shard go straight to storage)")
                return None
            if r.status_code in (200, 206):                 # no redirect: the URL itself serves the bytes
                self._direct, self._direct_until = self.url, float("inf")
                self.log(f"  GET {name} [{rng}] -> {r.status_code} {len(r._body):,} B")
                return r
            if r.status_code == 429 or r.status_code >= 500:
                self._rate_limited(r, name, rng)
                self._sleep(self._wait_for(r, wait))
                continue
            self.log(f"  resolve {name} -> {r.status_code}")
            raise HttpError(r.status_code, self.url, (r.text or "")[:200])
        raise HttpError(429, self.url, "still rate-limited after retries")

    def _rate_limited(self, r, name: str, rng: str):
        self.n_rate_limited += 1
        reset = _rate_limit_reset(r.headers)
        what = "rate-limited (resolver quota per IP)" if r.status_code == 429 else "server error"
        when = f", quota resets in {reset:.0f}s" if reset else ""
        hint = " — a free Hugging Face token (Data card) raises the quota" if r.status_code == 429 else ""
        self.log(f"  GET {name} [{rng}] -> {r.status_code} {what}{when}{hint}")

    @staticmethod
    def _wait_for(r, default: float) -> float:
        reset = _rate_limit_reset(r.headers)
        return min(600, max(default, reset + 1)) if reset else default

    def _get_range(self, start: int, end: int | None) -> bytes:
        rng = f"bytes={start}-" if end is None else f"bytes={start}-{end}"
        name = self.url.rsplit("/", 1)[-1]
        last = 429

        def gave_up():
            return HttpError(last, self.url, f"gave up on [{rng}] after {len(self.backoff)} retries (last status {last})")

        for _ in range(len(self.backoff) + 2):
            if not (self._direct and time.time() < self._direct_until):
                first = self._resolve(rng)
                if first is not None:
                    data = first._body
                    self.bytes_downloaded += len(data)
                    self._note_size(first.headers.get("Content-Range", ""), len(data), first.status_code)
                    return data
            for wait in self.backoff:
                try:
                    r = self._send(self._direct, rng)
                except self._requests.RequestException as e:
                    self.log(f"  GET {name} [{rng}] -> network error {type(e).__name__}; retry in {wait}s")
                    self._sleep(wait)
                    continue
                self.n_requests += 1
                self.n_storage += 1
                last = r.status_code
                if r.status_code in (200, 206):
                    data = r._body
                    self.bytes_downloaded += len(data)
                    self.log(f"  GET {name} [{rng}] -> {r.status_code} {len(data):,} B")
                    self._note_size(r.headers.get("Content-Range", ""), len(data), r.status_code)
                    if r.status_code == 200 and start > 0:
                        self.log("  warning: the server ignored the Range header — slicing in memory")
                        data = data[start:] if end is None else data[start:end + 1]
                    return data
                if r.status_code in (401, 403) and self._direct != self.url:
                    self.log(f"  GET {name} [{rng}] -> {r.status_code} (signed link expired) — resolving again")
                    self._direct = None
                    break
                if r.status_code == 429 or r.status_code >= 500:
                    self._rate_limited(r, name, rng)
                    self._sleep(self._wait_for(r, wait))
                    continue
                self.log(f"  GET {name} [{rng}] -> {r.status_code}")
                raise HttpError(r.status_code, self._direct, (r.text or "")[:200])
            else:
                raise gave_up()
        raise gave_up()

    def _note_size(self, content_range: str, n: int, status: int):
        if "/" in content_range:
            try:
                self._size = int(content_range.rsplit("/", 1)[1])
            except ValueError:
                pass
        elif status == 200 and self._size is None:
            self._size = n

    def _sleep(self, seconds: float):
        if not _sleep(seconds, self.should_stop):
            raise HttpError(499, self.url, "stopped by user")

    # ---- file protocol
    def _ensure_size(self):
        if self._size is None:
            # one suffix-range request returns the last 64 KB (holds the parquet footer) and the total size
            data = self._suffix(65536)
            if self._size is None:
                self._get_range(0, 0)                     # servers without suffix ranges
                if self._size is None:
                    raise HttpError(0, self.url, "server did not report a size")
            elif data:
                self._buf, self._buf_start = data, self._size - len(data)
        return self._size

    def _suffix(self, n: int) -> bytes | None:
        """`Range: bytes=-n`; None when the server does not support suffix ranges."""
        rng = f"bytes=-{n}"
        name = self.url.rsplit("/", 1)[-1]
        for wait in self.backoff:
            target = self._direct if (self._direct and time.time() < self._direct_until) else None
            try:
                r = self._send(target or self.url, rng, None if target else self._auth)
            except self._requests.RequestException as e:
                self.log(f"  GET {name} [{rng}] -> network error {type(e).__name__}; retry in {wait}s")
                self._sleep(wait)
                continue
            self.n_requests += 1
            if target is None:
                self.n_resolver += 1
                if r.status_code in (301, 302, 303, 307, 308) and r.headers.get("Location"):
                    loc = urllib.parse.urljoin(self.url, r.headers["Location"])
                    ttl = _signed_url_ttl(loc)
                    self._direct, self._direct_until = loc, time.time() + ttl
                    self.log(f"  resolve {name} -> {r.status_code} -> {urllib.parse.urlparse(loc).netloc} "
                             f"(signed link valid {ttl//60} min; the remaining reads of this shard go straight to storage)")
                    continue
            else:
                self.n_storage += 1
            if r.status_code == 206:
                data = r._body
                self.bytes_downloaded += len(data)
                self.log(f"  GET {name} [{rng}] -> 206 {len(data):,} B (file tail: size + parquet footer)")
                self._note_size(r.headers.get("Content-Range", ""), len(data), 206)
                return data
            if r.status_code in (401, 403) and target is not None:
                self._direct = None
                continue
            if r.status_code == 429 or r.status_code >= 500:
                self._rate_limited(r, name, rng)
                self._sleep(self._wait_for(r, wait))
                continue
            if r.status_code in (200, 416):
                self.log(f"  GET {name} [{rng}] -> {r.status_code} (no suffix-range support)")
                return None
            self.log(f"  GET {name} [{rng}] -> {r.status_code}")
            raise HttpError(r.status_code, self.url, (r.text or "")[:200])
        return None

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


def _language_range(pf, rg: int, col: int | None) -> tuple[str, str] | None:
    """(min, max) of the language column of a row group from the parquet footer statistics (no download)."""
    if col is None:
        return None
    try:
        st = pf.metadata.row_group(rg).column(col).statistics
        if st is None or not getattr(st, "has_min_max", False) or st.min is None or st.max is None:
            return None
        dec = lambda v: v.decode("utf-8", "replace") if isinstance(v, (bytes, bytearray)) else str(v)  # noqa: E731
        return dec(st.min), dec(st.max)
    except Exception:  # noqa: BLE001
        return None


def shard_records(url: str, langs: set[str], log=print, token: str | None = None, should_stop=None) -> tuple[list[dict], int]:
    """Return (rows in `langs`, bytes transferred for this shard) for one parquet shard (URL or local path).

    Row groups whose footer statistics (language min/max) cannot contain a wanted language are skipped without
    a single request — the dataset is sorted by language, so most row groups are single-language.
    """
    import pyarrow.parquet as pq

    out, nbytes = [], 0
    fh = _open(url, log=log, token=token, should_stop=should_stop)
    with fh:
        pf = pq.ParquetFile(fh)
        nrg = pf.metadata.num_row_groups
        rg0 = pf.metadata.row_group(0)
        lang_col = next((j for j in range(rg0.num_columns) if rg0.column(j).path_in_schema == "language"), None)
        log(f"  shard: {pf.metadata.num_rows} rows in {nrg} row group(s); looking for {sorted(langs)}")
        skipped = 0
        for rg in range(nrg):
            rng_ = _language_range(pf, rg, lang_col)
            if rng_ is not None and not any(rng_[0] <= l <= rng_[1] for l in langs):
                skipped += 1
                continue
            if rng_ is not None and rng_[0] == rng_[1]:          # single-language row group: exact, no request
                hit = {rng_[0]: pf.metadata.row_group(rg).num_rows} if rng_[0] in langs else {}
            else:
                lang_col_vals = pf.read_row_group(rg, columns=["language"]).column("language").to_pylist()
                hit = {l: lang_col_vals.count(l) for l in langs if lang_col_vals.count(l)}
            if not hit:
                log(f"  row group {rg+1}/{nrg}: no wanted languages — skipped")
                continue
            log(f"  row group {rg+1}/{nrg}: {hit} wanted rows — reading html+annotations")
            tbl = pf.read_row_group(rg, columns=COLUMNS)
            for row in tbl.to_pylist():
                if row["language"] not in langs:
                    continue
                html = row["html"] or ""
                anns = row.get("annotations") or []
                gold = gold_from_annotations(anns)
                if not gold["text"] or len(html) < 500:
                    continue
                out.append({"uuid": row["uuid"], "language": row["language"], "site": row["site"], "url": row["url"],
                            "html": html, "gold": gold})
        if skipped:
            log(f"  {skipped}/{nrg} row group(s) ruled out by the footer statistics (no request needed)")
        if isinstance(fh, HttpRangeFile):
            log(f"  downloaded {fh.bytes_downloaded/1e6:.2f} MB in {fh.n_requests} request(s): "
                f"{fh.n_resolver} to the rate-limited resolver, {fh.n_storage} straight to storage"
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


def _read_shard(url: str, wanted: set[str], log, tok, retries: int, should_stop) -> dict:
    """Read one shard with retries (runs in a worker thread). Never raises for expected failures."""
    name = url.rsplit("/", 1)[-1]
    kind = detail = None
    for attempt in range(max(1, retries)):
        try:
            recs, nbytes = shard_records(url, wanted, log=log, token=tok, should_stop=should_stop)
            return {"recs": recs, "nbytes": nbytes}
        except Exception as e:  # noqa: BLE001
            kind, wait = _classify(e)
            detail = f"{type(e).__name__}: {str(e)[:160]}"
            if kind == "stopped":
                return {"stopped": True, "kind": kind, "detail": detail}
            if kind in ("auth", "forbidden"):
                return {"fatal": kind, "kind": kind, "detail": detail}
            if kind == "missing":
                log(f"{name}: missing ({detail}) — this shard does not exist, skipping it")
                return {"gone": True, "kind": kind, "detail": detail}
            if attempt < retries - 1:
                hint = " — a free Hugging Face token (Data card) raises the quota" if kind == "rate" else ""
                log(f"{name}: {kind} error ({detail}) — retry {attempt+1}/{retries-1} in {wait:g}s{hint}")
                if not _sleep(wait, should_stop):
                    return {"stopped": True, "kind": "stopped", "detail": "stopped by user"}
            else:
                log(f"{name}: {kind} error ({detail}) — will retry this shard on the next run")
    return {"recs": None, "nbytes": 0, "kind": kind, "detail": detail}


def download(repo: str = "ispras-crawlers/newsxlm", langs=("en", "fa", "ja"), max_per_lang: int = 400,
             max_mb: int = 600, cache_dir="data/cache", delay: float = 1.0, shards=None, log=print, retries: int = 4,
             progress=None, max_shards: int = 0, stall_limit: int = 0, should_stop=None, token: str | None = None,
             workers: int = 4) -> dict:
    """Download up to `max_per_lang` gold-labelled pages per language, reading at most ~`max_mb` MB per run.

    Shards are read by `workers` threads (one metered request each); pages are stored in shard order.
    """
    from concurrent.futures import ThreadPoolExecutor

    cache = Cache.shared(cache_dir, log=lambda m: log(f"  {m}"))
    tok = token or os.environ.get("HF_TOKEN") or None
    log(f"transport: {_transport()}  (MINIXTRACT_TRANSPORT=hf switches to the huggingface_hub client) · "
        f"auth: {'HF token ' + tok[:5] + '…' + tok[-3:] if tok else 'anonymous (set a token to raise the limit)'}")
    state = _load_state(cache)
    # `missing_shards` is per-run information only (shards are never skipped permanently: a "missing" verdict
    # from an older version could have been a masked rate limit). Older state files may hold such verdicts.
    stale = state.pop("missing_shards", None) or state.pop("skipped_shards", None) or []
    if stale:
        log(f"note: {len(stale)} shard(s) skipped by a previous run will be tried again")
    state["skipped_shards"] = {}
    langs = list(langs)
    counts = label_counts(cache)
    step = max_mb * 1_000_000                      # bytes read per run ("step"); reruns continue, nothing is capped for good
    target = max(1, max_per_lang * len(langs))
    run_bytes = 0
    workers = max(1, int(workers))

    def pages_frac():
        return sum(min(counts[l], max_per_lang) for l in langs) / target

    def report(frac, label=""):
        if progress:
            progress(min(0.99, frac), label)

    report(pages_frac() * 0.3, "pages")
    urls = shards or list_shards(repo, log=log, token=tok, should_stop=should_stop)
    todo = [u for u in urls if u not in state["done_shards"]]
    log(f"{len(urls)} shards listed ({len(state['done_shards'])} already finished, {len(todo)} to read); "
        f"cached pages: {dict((l, counts[l]) for l in langs)}; this step reads up to {max_mb} MB "
        f"(click Download data again to continue); {workers} shards in parallel")
    visited = processed = 0
    last_err, identical, rate_streak, step_done = None, 0, 0, False
    last_outcome = {"label": "pages"}
    queue: list = []
    it = iter(enumerate(urls))
    finished_input = False

    def submit():
        """Queue the next unfinished shard(s (main thread only)."""
        nonlocal visited, finished_input, stopped
        while not finished_input and len(queue) < workers:
            if should_stop and should_stop():
                log("stopped by user — everything cached so far is kept; click Download data again anytime")
                stopped = finished_input = True
                return
            i, url = next(it, (None, None))
            if url is None:
                finished_input = True
                return
            if url in state["done_shards"]:
                continue
            if max_shards and visited >= max_shards:
                log(f"shard cap reached ({max_shards} visited this run) — rerun the download to continue")
                finished_input = True
                return
            if all(counts[l] >= max_per_lang for l in langs):
                log("all per-language caps reached")
                finished_input = True
                return
            if run_bytes >= step:
                log(f"step complete: {run_bytes/1e6:.0f} MB read this run. Click Download data again to continue — "
                    f"finished shards are skipped, nothing is downloaded twice.")
                finished_input = True
                step_done = True
                return
            wanted = {l for l in langs if counts[l] < max_per_lang}
            visited += 1
            queue.append((i, url, ex.submit(_read_shard, url, wanted, log, tok, retries, should_stop)))

    def handle(i, url, res) -> str:
        """Store one shard's pages; returns 'stop' | 'fatal' | '' (main thread only)."""
        nonlocal processed, run_bytes, last_err, identical, rate_streak, step_done
        name = url.rsplit("/", 1)[-1]
        processed += 1
        t1 = time.time()
        if res.get("stopped"):
            log("stopped by user — everything cached so far is kept; click Download data again anytime")
            return "stop"
        if res.get("fatal"):
            kind, detail = res["kind"], res["detail"]
            log(f"[{i+1}/{len(urls)}] {name}: {kind} ({detail}) — stopping. "
                + ("The saved Hugging Face token was rejected: fix or remove it in the Data card." if kind == "auth"
                   else "Access was refused. If a token is saved in the Data card, check that it is valid; "
                        "otherwise your network may block huggingface.co."))
            return "fatal"
        if res.get("gone"):
            state["skipped_shards"][url] = f"{res['kind']}: {res['detail']}"
            state.get("failed_shards", {}).pop(url, None)
            identical, last_err, rate_streak = 0, None, 0
            _save_state(cache, state)
            return ""
        recs, kind, detail = res.get("recs"), res.get("kind"), res.get("detail")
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
                return "stop"
            return ""
        nbytes = res["nbytes"]
        state["traffic_bytes"] += nbytes
        run_bytes += nbytes
        identical, last_err, rate_streak = 0, None, 0          # the shard was read: any error streak ends
        state.get("failed_shards", {}).pop(url, None)
        new_rows = []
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
        if new_rows:
            log(f"[{i+1}/{len(urls)}] +{len(new_rows)} pages ({nbytes/1e6:.1f} MB, traffic {state['traffic_bytes']/1e6:.0f} MB) "
                f"total={dict((l, counts[l]) for l in langs)}")
        else:
            log(f"[{i+1}/{len(urls)}] {name}: no wanted-language rows — skipped")
        last_outcome["label"] = f"shard {processed}/{len(todo)}" + (f" +{len(new_rows)} pages" if new_rows else " · no wanted rows")
        return ""

    stopped = fatal = False
    try:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="shard") as ex:
            while True:
                submit()
                if not queue:
                    break
                i, url, fut = queue.pop(0)
                res = fut.result()
                try:
                    outcome = handle(i, url, res)
                except RuntimeError:
                    for _, _, f in queue:
                        f.cancel()
                    raise
                outcome_frac = 0.7 * processed / max(1, len(todo)) + 0.3 * pages_frac()
                report(outcome_frac, f"{last_outcome['label']} · pages {dict((l, counts[l]) for l in langs)}")
                if outcome == "stop":
                    stopped = True
                elif outcome == "fatal":
                    fatal = True
                if stopped or fatal:
                    for _, _, f in queue:
                        f.cancel()
                    break
                if delay and outcome == "":
                    _sleep(delay, should_stop)
    finally:
        pass
    if stopped or fatal or step_done:
        pass
    result = _result(counts, langs, state, cache)
    result["step_complete"] = step_done or (run_bytes >= step)
    result["more_shards"] = sum(1 for u in urls if u not in state["done_shards"] and u not in state.get("skipped_shards", {}))
    if step_done:
        result["step_complete"] = True
    log(f"done: {result}")
    return result


def _result(counts: Counter, langs: list[str], state: dict, cache: Cache) -> dict:
    return {"pages": {l: counts[l] for l in langs}, "traffic_mb": round(state["traffic_bytes"] / 1e6, 1),
            "shards_done": len(state["done_shards"]), "failed_shards": len(state.get("failed_shards", {})),
            "labels": str(cache.root / NS / "labels.jsonl"), "step_complete": False}


def verify(cache_dir="data/cache", log=print) -> dict:
    """Re-hash cached NewsXLM pages; broken ones are removed so the next download re-fetches them."""
    cache = Cache.shared(cache_dir)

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
