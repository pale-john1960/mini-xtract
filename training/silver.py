"""Silver labels from publisher metadata plus a consensus body.

Labels produced per page (all optional):
  title   og:title / JSON-LD headline / <title> first segment
  date    ISO date from JSON-LD datePublished / article:published_time (day precision only)
  authors names from JSON-LD author / <meta name=author>
  body    text from JSON-LD articleBody or microdata itemprop=articleBody when present; otherwise the
          consensus of trafilatura, readability-lxml and the minixtract heuristic (used only when at least
          two of them agree with token-F1 >= 0.9, so the label is never a single extractor's guess).
"""
from __future__ import annotations

import importlib
import json
import re
from collections import Counter

from minixtract.dates import parse_dates
from minixtract.extract import _stitch, analyze, select_body
from minixtract.html import parse_html
from minixtract.metadata import split_authors
from minixtract.text import key as norm_key, tokens_for_metric


def _jsonld_bodies(page) -> list[str]:
    out = []
    for d in page.jsonld:
        v = d.get("articleBody")
        if isinstance(v, str) and len(v) >= 100:
            out.append(v)
        elif isinstance(v, list):
            out.extend(x for x in v if isinstance(x, str) and len(x) >= 100)
    return out


def _microdata_bodies(root) -> list[str]:
    out = []
    for el in root.iter():
        ip = (el.get("itemprop") or "").lower()
        if ip in ("articlebody", "text"):
            t = " ".join(x.strip() for x in el.itertext() if x.strip())
            if len(t) >= 100:
                out.append(t)
    return out


def _consensus_body(html: str, lang: str, an) -> tuple[str | None, str]:
    """Return (text, method) when at least two extractors agree, else (None, '')."""
    texts = {}
    try:
        import trafilatura

        t = trafilatura.extract(html, url=None, include_comments=False, include_tables=True, output_format="txt")
        if t and len(t) >= 100:
            texts["trafilatura"] = t
    except Exception:  # noqa: BLE001
        pass
    try:
        from readability import Document

        r = Document(html)
        t = r.summary(html_partial=True)
        t = re.sub(r"<[^>]+>", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        if len(t) >= 100:
            texts["readability"] = t
    except Exception:  # noqa: BLE001
        pass
    try:
        post, _, _ = select_body(an, None)
        chosen = [b for i, b in enumerate(an.blocks) if post[i] >= 0.5 and not b.hidden]
        t = _stitch(chosen)
        if len(t) >= 100:
            texts["heuristic"] = t
    except Exception:  # noqa: BLE001
        pass
    names = list(texts)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = texts[names[i]], texts[names[j]]
            f = _f1(a, b, lang)
            if f >= 0.9:
                # prefer the longer agreed text (agreement already implies near-equality)
                return (a if len(a) >= len(b) else b), f"{names[i]}+{names[j]}"
    return None, ""


def _f1(a: str, b: str, lang: str) -> float:
    ta, tb = tokens_for_metric(a, lang), tokens_for_metric(b, lang)
    if not ta or not tb:
        return 0.0
    hits = sum((Counter(ta) & Counter(tb)).values())
    return 2 * hits / (len(ta) + len(tb))


def silver_labels(html: str | bytes, url: str | None, lang: str | None = None, with_body: bool = True) -> dict:
    page = parse_html(html, url=url)
    if page is None:
        return {}
    labels: dict = {"title": None, "date": None, "authors": [], "body": None, "body_source": "", "lang": lang}
    # language: declared or detected
    an = None
    if lang is None:
        hints = page.lang_hints
        from minixtract.blocks import extract_blocks
        from minixtract.text import detect_language

        blocks = extract_blocks(page.body)
        text = " ".join(b.text for b in blocks if not b.hidden)[:20000]
        lang = detect_language(text, hints)
        labels["lang"] = lang
    # title
    t = page.meta_first("og:title")
    if not t:
        for d in page.jsonld:
            if isinstance(d.get("headline"), str):
                t = d["headline"]
                break
    if not t and page.title_text:
        parts = [p.strip() for p in re.split(r"\s*[|–—«»•·]\s*|\s*::\s*|\s+-\s+", page.title_text) if p.strip()]
        site = norm_key(page.site_name)
        parts = [p for p in parts if norm_key(p) != site] or parts
        t = parts[0] if parts else None
    if t and len(t) <= 300:
        labels["title"] = t.strip()
    # date (day precision only)
    date_str = None
    for d in page.jsonld:
        if isinstance(d.get("datePublished"), str):
            date_str = d["datePublished"]
            break
    date_str = date_str or page.meta_first("article:published_time", "datePublished", "publishdate", "pubdate", "date_published")
    if date_str:
        c = [c for c in parse_dates(date_str, lang=lang) if c.iso_date and c.precision == "day" and not c.relative]
        if c:
            labels["date"] = max(c, key=lambda c: c.score).iso_date
    # authors
    names = []
    for d in page.jsonld:
        a = d.get("author")
        if isinstance(a, dict) and isinstance(a.get("name"), str):
            names.append(a["name"])
        elif isinstance(a, list):
            for x in a:
                if isinstance(x, dict) and isinstance(x.get("name"), str):
                    names.append(x["name"])
                elif isinstance(x, str):
                    names.append(x)
        elif isinstance(a, str):
            names.append(a)
    for k in ("author", "article:author", "dc.creator", "parsely-author", "citation_author"):
        for v in page.meta.get(k, []):
            names.append(v)
    flat = []
    for n in names:
        for nm in split_authors(n):
            if nm and nm not in flat:
                flat.append(nm)
    labels["authors"] = flat[:5]
    # body
    if with_body:
        bodies = _jsonld_bodies(page) + _microdata_bodies(page.root)
        if bodies:
            labels["body"] = max(bodies, key=len)
            labels["body_source"] = "jsonld/microdata articleBody"
        else:
            if an is None:
                an = analyze(html, url=url, lang=lang)
            if an is not None:
                text, method = _consensus_body(html, lang, an)
                labels["body"], labels["body_source"] = text, method
    return labels


def label_index(out_dir="data/cache", limit_per_lang=None, log=print, progress=None, should_stop=None) -> dict:
    """Label every cached RSS page (consensus bodies take ~1 s/page); writes <cache>/rss/labels.jsonl."""
    from pathlib import Path

    from .feeds import load_index, read_page

    idx = load_index(out_dir)
    labels_path = Path(out_dir) / "rss" / "labels.jsonl"
    done = set()
    if labels_path.exists():
        for line in labels_path.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                try:
                    done.add(json.loads(line)["file"])
                except Exception:
                    pass
    counts = Counter()
    todo = [r for r in idx if r["file"] not in done and (not limit_per_lang or per_lang[r.get("lang") or "en"] < limit_per_lang)]
    rows = []
    per_lang = Counter()
    for k, rec in enumerate(todo):
        lang = rec.get("lang") or "en"
        if limit_per_lang and per_lang[lang] >= limit_per_lang:
            continue
        if rec["file"] in done:
            per_lang[lang] += 1
            continue
        html = read_page(out_dir, rec["file"])
        if progress:
            progress((k + 1) / max(1, len(todo)), f"labelling {k+1}/{len(todo)}")
        try:
            lab = silver_labels(html, rec["url"], lang=lang)
        except Exception as e:  # noqa: BLE001
            log(f"label error {rec['url']}: {type(e).__name__}")
            continue
        if (k + 1) % 5 == 0 or k + 1 == len(todo):
            log(f"labelled {k+1}/{len(todo)} pages ({rec['host']})")
        per_lang[lang] += 1
        lab.update({"url": rec["url"], "host": rec["host"], "lang": lang, "kind": rec.get("kind", "article"),
                    "file": rec["file"]})
        counts[(lang, "pages")] += 1
        for k in ("title", "date", "body"):
            counts[(lang, k)] += bool(lab.get(k))
        counts[(lang, "authors")] += bool(lab.get("authors"))
        rows.append(lab)
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    with open(labels_path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False).replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + "\n")
    print("labels:", dict(counts))
    return dict(counts)
