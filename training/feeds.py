"""Polite RSS/Atom crawler: fetch feeds, download article HTML, index it per language.

This is the data path that works from anywhere (no Hugging Face access needed). Pages carry publisher
metadata (JSON-LD / OpenGraph / meta) which `silver.py` turns into training labels.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from .cache import Cache

# Browser-like headers (requested by the user): many news sites answer 403 to unknown bots. Still polite:
# a delay between requests and only a handful of pages per feed. Override with MINIXTRACT_UA.
UA = os.environ.get("MINIXTRACT_UA") or (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")

# Public feeds. `kind` is "article" for news feeds and "index" for section/home pages used as negatives.
FEEDS = {
    "en": [
        "https://feeds.bbci.co.uk/news/world/rss.xml",
        "https://feeds.bbci.co.uk/news/technology/rss.xml",
        "https://rss.nytimes.com/services/xml/rss/nyt/World.xml",
        "https://feeds.npr.org/1001/rss.xml",
        "https://www.theguardian.com/world/rss",
        "https://feeds.arstechnica.com/arstechnica/index",
        "https://www.reddit.com/r/worldnews/.rss",
    ],
    "fa": [
        "https://feeds.bbci.co.uk/persian/rss.xml",
        "https://www.irna.ir/rss",
        "https://www.isna.ir/rss",
        "https://www.mehrnews.com/rss",
        "https://www.tabnak.ir/fa/rss/allnews",
        "https://www.khabaronline.ir/rss",
        "https://www.yjc.ir/fa/rss/allnews",
        "https://www.entekhab.ir/fa/rss/allnews",
    ],
    "ja": [
        "https://rss.itmedia.co.jp/rss/2.0/news_bursts.xml",
        "https://gigazine.net/news/rss_2.0/",
        "https://news.yahoo.co.jp/rss/topics/top-picks.xml",
        "https://www.japantimes.co.jp/feed/",
        "https://rss-bridge.net/?action=display&bridge=NhkNews&format=Atom",
    ],
}
# Pages that are not articles (home/section pages) -> negatives for the isArticle head.
INDEX_PAGES = {
    "en": ["https://www.bbc.com/news/world", "https://www.theguardian.com/world", "https://arstechnica.com/"],
    "fa": ["https://www.bbc.com/persian", "https://www.irna.ir/", "https://www.isna.ir/"],
    "ja": ["https://www.itmedia.co.jp/news/", "https://gigazine.net/", "https://news.yahoo.co.jp/"],
}


def http_get(url: str, timeout: int = 15) -> bytes:
    # percent-encode non-ASCII characters (Persian/Japanese URLs) before requesting
    parts = urllib.parse.urlsplit(url)
    url = urllib.parse.urlunsplit((parts.scheme, parts.netloc, urllib.parse.quote(parts.path, safe="/%:@!$&'()*+,;=~.-[]"),
                                   urllib.parse.quote(parts.query, safe="=&%:+,;/?@~"), parts.fragment))
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*", "Accept-Language": "en-US,en;q=0.9"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def parse_feed(data: bytes) -> list[dict]:
    """Return [{title, url}] from RSS 2.0 or Atom (namespace tolerant)."""
    items = []
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        # RSS feeds sometimes contain stray HTML entities; try a lenient regex fallback
        for m in re.finditer(rb"<item>(.*?)</item>", data, re.S):
            link = re.search(rb"<link>(?:<!\[CDATA\[)?\s*(.*?)\s*(?:\]\]>)?</link>", m.group(1), re.S)
            if link:
                items.append({"title": "", "url": link.group(1).decode("utf-8", "replace")})
        return items
    for el in root.iter():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag not in ("item", "entry"):
            continue
        url = None
        for ch in el:
            t = ch.tag.rsplit("}", 1)[-1]
            if t == "link" and ch.get("href"):
                url = ch.get("href")
            elif t == "link" and ch.text and ch.text.strip().startswith("http"):
                url = ch.text.strip()
            elif t == "link" and (ch.text or "").strip() and url is None:
                url = ch.text.strip()
        title = next((ch.text for ch in el if ch.tag.rsplit("}", 1)[-1] == "title"), "")
        if url:
            items.append({"title": (title or "").strip(), "url": url.strip()})
    return items


def crawl(langs=None, out_dir="data/cache", per_feed=12, delay=1.0, index_pages=True, feeds=None, timeout=15,
          max_pages=None, log=print, progress=None, should_stop=None) -> dict:
    """Download up to `per_feed` articles per feed for each language into the cache.
    Pages already in the cache (verified by size/sha) are never downloaded again."""
    cache = Cache.shared(out_dir)
    out = cache.root / "rss"
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "index.jsonl"
    seen = set()
    if index_path.exists():
        for line in index_path.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                try:
                    seen.add(json.loads(line)["url"])
                except Exception:
                    pass
    index_file = open(index_path, "a", encoding="utf-8")
    n_total = 0
    stats = {}
    feeds_all = feeds or FEEDS
    total_units = sum(len(feeds_all.get(l, [])) for l in (langs or list(feeds_all))) + (len(INDEX_PAGES) if index_pages else 0)
    units = 0

    def tick(n_new=0):
        nonlocal units
        units += 1
        if progress:
            progress(units / max(1, total_units), f"feed {units}/{max(1, total_units)}")

    for lang in langs or list(feeds_all):
        n_ok = 0
        if should_stop and should_stop():
            log("stopped by user — cached pages are kept")
            break
        for feed in feeds_all.get(lang, []):
            if should_stop and should_stop():
                log("stopped by user — cached pages are kept")
                break
            tick()
            try:
                items = parse_feed(http_get(feed, timeout))
            except Exception as e:  # noqa: BLE001
                log(f"[{lang}] feed failed {feed}: {type(e).__name__}")
                continue
            for it in items[:per_feed]:
                url = it["url"]
                if url in seen:
                    continue
                if should_stop and should_stop():
                    break
                seen.add(url)
                if max_pages and n_total >= max_pages:
                    break
                try:
                    html = http_get(url, timeout)
                except Exception as e:  # noqa: BLE001
                    log(f"[{lang}] skip {url[:80]}: {type(e).__name__}")
                    time.sleep(delay)
                    continue
                if _store(cache, index_file, lang, url, html, kind="article", feed=feed, title=it.get("title", "")):
                    n_ok += 1
                    n_total += 1
                time.sleep(delay)
        log(f"[{lang}] feeds done: {n_ok} new pages")
        if index_pages:
            for url in INDEX_PAGES.get(lang, []):
                tick()
                if url in seen:
                    continue
                seen.add(url)
                try:
                    html = http_get(url, timeout)
                    if _store(cache, index_file, lang, url, html, kind="index", feed="", title=""):
                        n_ok += 1
                except Exception as e:  # noqa: BLE001
                    log(f"[{lang}] index page failed {url}: {type(e).__name__}")
        stats[lang] = n_ok
    index_file.close()
    return stats


def _store(cache: Cache, index_file, lang: str, url: str, html: bytes, kind: str, feed: str, title: str) -> bool:
    sha = hashlib.sha256(html).hexdigest()[:16]
    key = f"rss/{lang}/{sha}"
    if not cache.has(key):
        cache.put(key, html, origin=url, meta={"url": url, "lang": lang, "kind": kind, "feed": feed})
    rec = {"url": url, "lang": lang, "kind": kind, "feed": feed, "feed_title": title, "sha": sha,
           "file": f"rss/{lang}/{sha}.gz", "host": urllib.parse.urlparse(url).netloc.lower()}
    index_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
    index_file.flush()
    return True


# Article URLs from the user's earlier (reference) project: encyclopaedia and documentation pages in en/fa/ja.
REFERENCE_URLS = [
    ("en", "https://en.wikipedia.org/wiki/Web_scraping"), ("en", "https://en.wikipedia.org/wiki/HTML"),
    ("en", "https://en.wikipedia.org/wiki/JavaScript"), ("en", "https://en.wikipedia.org/wiki/Machine_learning"),
    ("en", "https://en.wikipedia.org/wiki/Artificial_intelligence"),
    ("en", "https://developer.mozilla.org/en-US/docs/Web/HTTP/Overview"),
    ("en", "https://developer.mozilla.org/en-US/docs/Web/API/Fetch_API"),
    ("en", "https://docs.python.org/3/tutorial/introduction.html"),
    ("en", "https://www.gnu.org/philosophy/free-sw.en.html"), ("en", "https://www.w3.org/History.html"),
    ("en", "https://info.cern.ch/hypertext/WWW/TheProject.html"), ("en", "https://webaim.org/intro/"),
    ("en", "https://go.dev/doc/effective_go"), ("en", "https://web.dev/articles/howbrowserswork"),
    ("fa", "https://fa.wikipedia.org/wiki/تهران"), ("fa", "https://fa.wikipedia.org/wiki/هوش_مصنوعی"),
    ("fa", "https://fa.wikipedia.org/wiki/اینترنت"), ("fa", "https://fa.wikipedia.org/wiki/زبان_فارسی"),
    ("fa", "https://fa.wikipedia.org/wiki/برنامه‌نویسی"), ("fa", "https://fa.wikipedia.org/wiki/ماه"),
    ("fa", "https://fa.wikipedia.org/wiki/ورزش"), ("fa", "https://fa.wikipedia.org/wiki/موسیقی"),
    ("ja", "https://ja.wikipedia.org/wiki/東京"), ("ja", "https://ja.wikipedia.org/wiki/人工知能"),
    ("ja", "https://ja.wikipedia.org/wiki/インターネット"), ("ja", "https://ja.wikipedia.org/wiki/日本語"),
    ("ja", "https://ja.wikipedia.org/wiki/プログラミング"), ("ja", "https://ja.wikipedia.org/wiki/月"),
    ("ja", "https://ja.wikipedia.org/wiki/スポーツ"), ("ja", "https://ja.wikipedia.org/wiki/音楽"),
]


def crawl_reference(out_dir="data/cache", log=print, should_stop=None, urls=None) -> dict:
    """Fetch the reference project's article list once (cached like RSS pages, labelled by the same silver step)."""
    cache = Cache.shared(out_dir, log=log)
    known = {r["url"] for r in load_index(out_dir)}
    out = Path(out_dir) / "rss"
    out.mkdir(parents=True, exist_ok=True)
    n, failed = 0, 0
    with open(out / "index.jsonl", "a", encoding="utf-8") as index_file:
        for lang, url in (urls or REFERENCE_URLS):
            if should_stop and should_stop():
                break
            if url in known:
                continue
            try:
                html = http_get(url, timeout=25)
            except Exception as e:  # noqa: BLE001
                failed += 1
                if failed <= 3:
                    log(f"[{lang}] reference page failed {url}: {type(e).__name__}")
                continue
            _store(cache, index_file, lang, url, html, "article", "reference", "reference list")
            n += 1
            time.sleep(0.5)
    log(f"reference URL list: {n} new page(s)" + (f", {failed} refused by the site (HTTP error) — skipped" if failed else "")
        + " (now labelled like the RSS pages)")
    return {"new": n}


def load_index(out_dir="data/cache") -> list[dict]:
    p = Path(out_dir) / "rss" / "index.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").split("\n") if l.strip()]


def read_page(cache_dir: str, file: str) -> bytes:
    """Read a cached page (`file` is relative to the cache root, gzip-aware)."""
    import gzip as _gz

    p = Path(cache_dir) / file
    return _gz.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes()
