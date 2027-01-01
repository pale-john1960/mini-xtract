"""Public gold benchmark datasets as extra training data (all downloaded once, then kept).

Sources (the same ones the user's reference project used):
  Scrapinghub article-extraction-benchmark   181 pages, MIT      https://github.com/scrapinghub/article-extraction-benchmark
  WCXB web-content-extraction-benchmark    2,008 pages, CC-BY-4.0 https://github.com/Murrough-Foley/web-content-extraction-benchmark
  WebMainBench                              7,809 pages, Apache-2.0 (a 545-page subset is the default)
                                            https://huggingface.co/datasets/opendatalab/WebMainBench

Archives live in `data/downloads/` (resumable download, never repeated once a file is complete). If you already
have them, put `scrapinghub.tar.gz`, `wcxb.tar.gz`, `webmainbench_545.jsonl` or `webmainbench.jsonl` there.
Pages are stored in the content cache (`bench/<source>/<id>.gz`) and labelled in `bench/labels.jsonl` with the
same schema as the other sources, so training and testing pick them up automatically.
"""
from __future__ import annotations

import gzip
import io
import json
import os
import re
import tarfile
import time
from pathlib import Path

from .cache import Cache, replace_with_retry
from .newsxlm import BROWSER_UA, HttpError, _classify, _sleep

NS = "bench"
SCRAPINGHUB_URL = "https://codeload.github.com/scrapinghub/article-extraction-benchmark/tar.gz/refs/heads/master"
WCXB_URLS = ["https://codeload.github.com/Murrough-Foley/web-content-extraction-benchmark/tar.gz/refs/heads/main",
             "https://codeload.github.com/Murrough-Foley/web-content-extraction-benchmark/tar.gz/refs/heads/master"]
WMB_545_URL = "https://huggingface.co/datasets/opendatalab/WebMainBench/resolve/main/WebMainBench_545.jsonl"
WMB_FULL_URL = "https://huggingface.co/datasets/opendatalab/WebMainBench/resolve/main/webmainbench.jsonl"


def downloads_dir(cache_dir) -> Path:
    return Path(cache_dir).parent / "downloads"


def fetch(url: str, dest: Path, log=print, should_stop=None, token: str | None = None, retries: int = 5) -> Path:
    """Download a whole file with resume support; an existing complete file is reused untouched."""
    import requests

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        log(f"  using saved {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")
        return dest
    part = dest.with_name(dest.name + ".part")
    s = requests.Session()
    s.headers.update({"User-Agent": os.environ.get("MINIXTRACT_UA") or BROWSER_UA, "Accept": "*/*"})
    if token:
        s.headers["Authorization"] = f"Bearer {token}"
    t0 = time.time()
    for attempt in range(retries):
        if should_stop and should_stop():
            log("stopped by user — the partial file is kept and the download resumes next time")
            return None
        pos = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={pos}-"} if pos else {}
        try:
            with s.get(url, headers=headers, stream=True, timeout=(20, 120), allow_redirects=True) as r:
                if r.status_code == 416 and pos:
                    replace_with_retry(part, dest)
                    log(f"  {dest.name} complete ({pos/1e6:.1f} MB)")
                    return dest
                if r.status_code in (401, 403, 404):
                    raise HttpError(r.status_code, url)
                if r.status_code == 429 or r.status_code >= 500:
                    raise HttpError(r.status_code, url)
                r.raise_for_status()
                mode = "ab" if (pos and r.status_code == 206) else "wb"
                total = int(r.headers.get("Content-Length") or 0) + (pos if mode == "ab" else 0)
                got = pos if mode == "ab" else 0
                mark = got
                log(f"  downloading {dest.name} from {url}" + (f" (resuming at {got/1e6:.1f} MB)" if got else ""))
                with open(part, mode) as f:
                    for chunk in r.iter_content(1 << 16):
                        f.write(chunk)
                        got += len(chunk)
                        if got - mark >= 20_000_000:
                            mark = got
                            log(f"    {dest.name}: {got/1e6:.0f} MB" + (f" / {total/1e6:.0f} MB" if total else ""))
                        if should_stop and should_stop():
                            raise HttpError(499, url)
                if total and got < total:
                    raise IOError(f"incomplete {got}/{total}")
                replace_with_retry(part, dest)
                log(f"  saved {dest} ({got/1e6:.1f} MB, {time.time()-t0:.0f}s)")
                return dest
        except HttpError as e:
            kind, wait = _classify(e)
            if kind == "stopped":
                log("stopped by user — the partial file is kept and the download resumes next time")
                return None
            if kind in ("missing", "auth", "forbidden"):
                log(f"  {dest.name}: {kind} ({e})")
                return None
            log(f"  {dest.name}: {kind} error ({e}) — retry {attempt+1}/{retries-1} in {wait}s")
            _sleep(wait, should_stop)
        except (requests.RequestException, OSError) as e:
            log(f"  {dest.name}: {type(e).__name__}: {str(e)[:100]} — retry {attempt+1}/{retries-1} in {5*(attempt+1)}s (partial kept)")
            _sleep(5 * (attempt + 1), should_stop)
    log(f"  {dest.name}: gave up — the partial file is kept; run the download again to resume")
    return None


# ---------------------------------------------------------------- labels
def _iso_date(text) -> str | None:
    from minixtract.dates import parse_dates

    for c in parse_dates(str(text or ""), lang="en"):
        if c.iso_date and not c.relative:
            return c.iso_date
    return None


def _authors(v) -> list[str]:
    if not v:
        return []
    if isinstance(v, str):
        v = [v]
    return [str(a).strip() for a in v if str(a).strip()][:5]


def _lang_of(text: str, hint: str | None) -> str:
    from minixtract.text import detect_language

    return detect_language(text or "", hints=[hint] if hint else None)


def _text_of_html(html: str) -> str:
    from lxml import html as lh

    from minixtract.text import clean_text

    try:
        return clean_text(lh.fromstring(html).text_content())
    except Exception:  # noqa: BLE001
        return clean_text(re.sub(r"<[^>]+>", " ", html or ""))


def _existing_files(cache: Cache) -> set[str]:
    p = cache.root / NS / "labels.jsonl"
    if not p.exists():
        return set()
    out = set()
    for line in p.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            try:
                out.add(json.loads(line)["file"])
            except Exception:  # noqa: BLE001
                pass
    return out


def _store(cache: Cache, source: str, fid: str, html: str, url: str, title, authors, date_raw, body, lang_hint,
           log, existing: set[str]) -> dict | None:
    from .dataset import registrable

    key = f"{NS}/{source}/{fid}"
    if key in existing or cache.has(key):
        return None
    if not html or len(html) < 500 or not body:
        return None
    lang = _lang_of(body, lang_hint)
    host = registrable(url.split("/")[2] if "//" in url else "") or f"{source}.local"
    if not cache.put(key, html.encode("utf-8"), origin=url, meta={"lang": lang, "url": url, "site": host}):
        return None
    log(f"  cache: saved {key}.gz ({len(html):,} B raw) ← {host}")
    return {"url": url, "host": host, "lang": lang, "kind": "article", "file": f"{key}.gz", "uuid": fid,
            "title": title or None, "date": _iso_date(date_raw), "date_raw": str(date_raw) if date_raw else None,
            "authors": _authors(authors), "body": body, "body_source": f"{source}-gold"}


def _append(cache: Cache, rows: list[dict]):
    if not rows:
        return
    p = cache.root / NS / "labels.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False).replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + "\n")


def _open_member(tf, m) -> bytes:
    data = tf.extractfile(m).read()
    return gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data


# ---------------------------------------------------------------- importers
def import_scrapinghub(cache_dir, archive: Path | None = None, log=print, should_stop=None) -> dict:
    cache = Cache.shared(cache_dir, log=log)
    archive = archive or downloads_dir(cache_dir) / "scrapinghub.tar.gz"
    if not Path(archive).exists():
        got = fetch(SCRAPINGHUB_URL, archive, log=log, should_stop=should_stop)
        if not got:
            return {"scrapinghub": 0}
        archive = got
    existing = _existing_files(cache)
    gold, htmls, rows, n = {}, {}, [], 0
    with tarfile.open(archive, "r:gz") as tf:
        for m in tf.getmembers():
            name = m.name.split("/", 1)[-1]
            if name == "ground-truth.json":
                gold = json.load(tf.extractfile(m))
            elif name.startswith("html/") and m.isfile():
                fid = os.path.basename(name).replace(".gz", "").replace(".html", "")
                htmls[fid] = _open_member(tf, m).decode("utf-8", errors="replace")
    log(f"scrapinghub: {len(gold)} labelled pages in the archive")
    for fid, g in gold.items():
        if should_stop and should_stop():
            break
        if fid not in htmls:
            continue
        r = _store(cache, "scrapinghub", re.sub(r"[^A-Za-z0-9_-]", "_", fid)[:60], htmls[fid], g.get("url") or f"https://bench.local/{fid}",
                   g.get("title"), g.get("author") or g.get("authors"), g.get("date") or g.get("publish_date"),
                   g.get("articleBody") or g.get("text"), None, log, existing)
        if r:
            rows.append(r)
            n += 1
    _append(cache, rows)
    log(f"scrapinghub: +{n} new pages (gold title/author/date/body)")
    return {"scrapinghub": n}


def import_wcxb(cache_dir, archive: Path | None = None, log=print, should_stop=None) -> dict:
    cache = Cache.shared(cache_dir, log=log)
    archive = archive or downloads_dir(cache_dir) / "wcxb.tar.gz"
    if not Path(archive).exists():
        for url in WCXB_URLS:
            got = fetch(url, archive, log=log, should_stop=should_stop)
            if got:
                archive = got
                break
        else:
            return {"wcxb": 0}
    existing = _existing_files(cache)
    gts, htmls, rows, n = {}, {}, [], 0
    with tarfile.open(archive, "r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            name = m.name.split("/", 1)[-1]
            mg = re.search(r"(?:^|/)ground[-_]truth/([^/]+)\.json$", name)
            mh = re.search(r"(?:^|/)html/([^/]+)\.html(?:\.gz)?$", name)
            if mg and mg.group(1) not in gts:
                try:
                    gts[mg.group(1)] = json.load(tf.extractfile(m))
                except Exception:  # noqa: BLE001
                    pass
            elif mh and mh.group(1) not in htmls:
                htmls[mh.group(1)] = _open_member(tf, m).decode("utf-8", errors="replace")
    log(f"wcxb: {len(gts)} ground-truth + {len(htmls)} html files in the archive")
    for fid in sorted(gts):
        if should_stop and should_stop():
            break
        if fid not in htmls:
            continue
        g = (gts[fid].get("ground_truth") or {}) if isinstance(gts[fid], dict) else {}
        r = _store(cache, "wcxb", re.sub(r"[^A-Za-z0-9_-]", "_", fid)[:60], htmls[fid], gts[fid].get("url") or f"https://wcxb.local/{fid}",
                   g.get("title"), g.get("author"), g.get("publish_date") or g.get("date"), g.get("main_content"), None, log, existing)
        if r:
            rows.append(r)
            n += 1
    _append(cache, rows)
    log(f"wcxb: +{n} new pages (gold title/author/date/body)")
    return {"wcxb": n}


def import_webmainbench(cache_dir, path: Path | None = None, full: bool = False, log=print, should_stop=None,
                        token: str | None = None, limit: int = 0) -> dict:
    cache = Cache.shared(cache_dir, log=log)
    path = Path(path) if path else downloads_dir(cache_dir) / ("webmainbench.jsonl" if full else "webmainbench_545.jsonl")
    if not path.exists():
        got = fetch(WMB_FULL_URL if full else WMB_545_URL, path, log=log, should_stop=should_stop, token=token)
        if not got:
            return {"webmainbench": 0}
        path = got
    existing = _existing_files(cache)
    rows, n, seen, langs = [], 0, 0, {}
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if should_stop and should_stop():
                break
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            html = d.get("html") or ""
            seen += 1
            if limit and n >= limit:
                break
            main_html = d.get("main_html") or ""
            if main_html:
                body = _text_of_html(main_html)
            else:
                body = d.get("groundtruth_content") or d.get("convert_main_content") or ""
            meta = d.get("meta") or {}
            fid = str(d.get("track_id") or f"wmb{seen}")
            r = _store(cache, "webmainbench", re.sub(r"[^A-Za-z0-9_-]", "_", fid)[:60], html, d.get("url") or f"https://wmb.local/{fid}",
                       meta.get("title"), meta.get("author") or meta.get("authors"), meta.get("date") or meta.get("publish_date") or meta.get("published_time"),
                       body, (meta.get("language") or "").split("-")[0] or None, log, existing)
            if r:
                rows.append(r)
                n += 1
                langs[r["lang"]] = langs.get(r["lang"], 0) + 1
    _append(cache, rows)
    log(f"webmainbench: +{n} new pages {langs}")
    return {"webmainbench": n}


SOURCES = ("scrapinghub", "wcxb", "webmainbench")


def run(cache_dir, log=print, progress=None, should_stop=None, token: str | None = None,
        sources=("scrapinghub", "wcxb", "webmainbench"), webmainbench: str = "545") -> dict:
    """Import the configured benchmark datasets; returns per-source counts of newly stored pages."""
    out = {}
    todo = [s for s in SOURCES if s in sources]
    for k, src in enumerate(todo):
        if should_stop and should_stop():
            log("stopped by user — imported pages are kept; click Download data again to continue")
            break
        if progress:
            progress(k / max(1, len(todo)), f"benchmark data · {src}")
        log(f"benchmark dataset · {src}")
        if src == "scrapinghub":
            out.update(import_scrapinghub(cache_dir, log=log, should_stop=should_stop))
        elif src == "wcxb":
            out.update(import_wcxb(cache_dir, log=log, should_stop=should_stop))
        elif src == "webmainbench":
            if webmainbench in ("0", "false", "none", "off", ""):
                continue
            out.update(import_webmainbench(cache_dir, log=log, should_stop=should_stop, token=token,
                                           full=webmainbench == "full"))
    return out


def label_counts(cache_dir) -> dict:
    p = Path(cache_dir) / NS / "labels.jsonl"
    c: dict = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                try:
                    c[json.loads(line)["lang"]] = c.get(json.loads(line)["lang"], 0) + 1
                except Exception:  # noqa: BLE001
                    pass
    return c
