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
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

from minixtract.dates import parse_dates

from .cache import Cache

PARQUET_API = "https://datasets-server.huggingface.co/parquet?dataset={repo}"
COLUMNS = ["uuid", "language", "site", "url", "html", "annotations"]
NS = "newsxlm"


def list_shards(repo: str) -> list[str]:
    import urllib.request

    with urllib.request.urlopen(PARQUET_API.format(repo=repo), timeout=60) as r:
        data = json.load(r)
    return [f["url"] for f in data.get("parquet_files", [])]


def _hf_path(url: str) -> str | None:
    """https://huggingface.co/datasets/{repo}/resolve/{rev}/{file} -> hf://datasets/{repo}@{rev}/{file}"""
    m = re.match(r"https://huggingface\.co/datasets/([^/]+/[^/]+)/resolve/([^/]+)/(.+)$", url)
    if not m:
        return None
    from urllib.parse import unquote

    return f"hf://datasets/{m.group(1)}@{unquote(m.group(2))}/{unquote(m.group(3))}"


_HTTPS_FS = None
_HF_FS = None


def _transport() -> str:
    """'https' (default — plain range reads on the resolve endpoint, the path that works everywhere)
    or 'hf' (huggingface_hub's HfFileSystem client; set MINIXTRACT_TRANSPORT=hf to try it)."""
    return os.environ.get("MINIXTRACT_TRANSPORT", "https").strip().lower()


def _https_fs():
    global _HTTPS_FS
    if _HTTPS_FS is None:
        import fsspec

        tok = os.environ.get("HF_TOKEN")
        headers = {"Authorization": f"Bearer {tok}"} if tok else None
        _HTTPS_FS = fsspec.filesystem("https", headers=headers)
    return _HTTPS_FS


def _hf_fs():
    global _HF_FS
    if _HF_FS is None:
        from huggingface_hub import HfFileSystem

        _HF_FS = HfFileSystem(token=os.environ.get("HF_TOKEN") or None)
    return _HF_FS


def _open(url: str, log=print):
    """Random-access handle for a parquet shard. Local paths go straight to open()."""
    if not url.startswith(("http://", "https://")):
        log(f"open (local file): {url}")
        return open(url, "rb")
    if _transport() == "hf":
        try:
            hf = _hf_path(url)
            log(f"open [transport=hf]: {hf or url}")
            return _hf_fs().open(hf or url, "rb", block_size=8 * 2**20)
        except ImportError:
            log("MINIXTRACT_TRANSPORT=hf but huggingface_hub is not installed — falling back to https")
    log(f"open [transport=https]: {url}")
    return _https_fs().open(url, "rb", block_size=8 * 2**20)


def _status_of(exc: BaseException) -> int | None:
    """Dig an HTTP status out of an exception chain (aiohttp uses .status, requests .status_code, ...)."""
    cur, seen = exc, set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        for attr in ("status", "status_code", "code"):
            v = getattr(cur, attr, None)
            if isinstance(v, int) and 100 <= v < 600:
                return v
        cur = getattr(cur, "__cause__", None)
    m = re.search(r"\b([45]\d\d)\b", str(exc))
    return int(m.group(1)) if m else None


def _classify(exc: Exception) -> tuple[str, int]:
    """(kind, seconds to wait): rate | missing | auth | forbidden | server | network | other."""
    text = f"{type(exc).__name__}: {exc}".lower()
    st = _status_of(exc)
    name = type(exc).__name__.lower()
    if st == 429 or "429" in text or "too many requests" in text or "rate limit" in text:
        return "rate", 30
    if st == 404 or "entrynotfound" in name or "filenotfounderror" in name:
        return "missing", 0
    if st == 401:
        return "auth", 0
    if st == 403:
        return "forbidden", 0
    if st is not None and 500 <= st < 600:
        return "server", 20
    if st is None and any(w in text for w in ("timed out", "timeout", "connection", "incomplete read", "reset by peer")):
        return "network", 15
    return "other", 10


def shard_records(url: str, langs: set[str], log=print) -> tuple[list[dict], int]:
    """Return (rows in `langs`, bytes of html+annotations read) for one parquet shard (URL or local path)."""
    import pyarrow.parquet as pq

    out, nbytes = [], 0
    with _open(url, log=log) as fh:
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
             progress=None, max_shards: int = 0, stall_limit: int = 40, should_stop=None) -> dict:
    """Download up to `max_per_lang` gold-labelled pages per language, reading at most ~`max_mb` MB."""
    cache = Cache(cache_dir, log=lambda m: log(f"  {m}"))
    log(f"transport: {_transport()}  (MINIXTRACT_TRANSPORT=hf switches to the huggingface_hub client)")
    state = _load_state(cache)
    langs = list(langs)
    counts = label_counts(cache)
    budget = max_mb * 1_000_000
    target = max(1, max_per_lang * len(langs))

    def report(frac, label=""):
        if progress:
            progress(min(0.99, frac), label)

    report(sum(min(counts[l], max_per_lang) for l in langs) / target, "pages")
    urls = shards or list_shards(repo)
    log(f"{len(urls)} shards listed; cached pages: {dict((l, counts[l]) for l in langs)}; budget {max_mb} MB")
    visited = stall = 0
    last_err, identical = None, 0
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
        recs, nbytes, gone = None, 0, False
        for attempt in range(max(1, retries)):
            try:
                recs, nbytes = shard_records(url, wanted, log=log)
                break
            except Exception as e:  # noqa: BLE001
                kind, wait = _classify(e)
                detail = f"{type(e).__name__}: {str(e)[:140]}"
                if kind in ("missing", "auth", "forbidden"):
                    hint = " (this dataset is public; if your network needs a proxy/token, set HF_TOKEN)" if kind != "missing" else ""
                    log(f"[{i+1}/{len(urls)}] {url.rsplit('/', 1)[-1]}: {kind} ({detail}){hint} — skipping")
                    gone = True
                    break
                if attempt < retries - 1:
                    hint = " (set the HF_TOKEN environment variable to raise the limit)" if kind == "rate" else ""
                    log(f"[{i+1}/{len(urls)}] {url.rsplit('/', 1)[-1]}: {kind} error ({detail}) — retry {attempt+1}/{retries-1} in {wait}s{hint}")
                    if detail == last_err:
                        identical += 1
                        if identical >= 2:
                            raise RuntimeError(
                                f"the same error repeats on every shard ({detail}) — this looks like a bug or a "
                                f"blocked network, not a transient hiccup; download stopped, cached pages are kept")
                    else:
                        identical, last_err = 0, detail
                    for _ in range(wait * 2):
                        if should_stop and should_stop():
                            break
                        time.sleep(0.5)
                else:
                    log(f"[{i+1}/{len(urls)}] {url.rsplit('/', 1)[-1]}: {kind} error ({detail}) — will retry on the next download run")
        if gone:
            state.setdefault("missing_shards", []).append(url)
            _save_state(cache, state)
            continue
        if recs is None:
            state.setdefault("failed_shards", {})[url] = "retry on next run"
            _save_state(cache, state)
            continue
        state["traffic_bytes"] += nbytes
        new_rows = []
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
    result = {"pages": {l: counts[l] for l in langs}, "traffic_mb": round(state["traffic_bytes"] / 1e6, 1),
              "shards_done": len(state["done_shards"]), "failed_shards": len(state.get("failed_shards", {})),
              "labels": str(cache.root / NS / "labels.jsonl")}
    log(f"done: {result}")
    return result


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
    args = ap.parse_args(argv)
    if args.list:
        for u in list_shards(args.repo):
            print(u)
        return 0
    if args.verify:
        verify(args.cache)
    download(args.repo, tuple(args.langs.split(",")), args.max_per_lang, args.max_mb, args.cache, args.delay, retries=args.retries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
