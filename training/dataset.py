"""Turn labelled pages into feature rows for every head (parquet caches)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from minixtract import features as F
from minixtract.extract import analyze
from minixtract.metadata import author_features, date_features, page_features, split_authors, title_features
from minixtract.text import key as norm_key, tokens_for_metric

POS, NEG, IGNORE = 1.0, 0.0, -1.0


def registrable(host: str) -> str:
    h = (host or "").lower().split(":")[0]
    if h.startswith("www."):
        h = h[4:]
    parts = h.split(".")
    if len(parts) >= 3 and parts[-2] in ("co", "com", "org", "net", "gov", "ac") and parts[-1] in ("uk", "jp", "au", "br", "in", "kr", "cn", "tw", "za", "nz"):
        return ".".join(parts[-3:])
    return ".".join(parts[-2:]) if len(parts) >= 2 else h


def _overlap_label(block_text: str, gold_counter: Counter, lang: str) -> tuple[float, float]:
    """Return (label, block recall of gold tokens)."""
    toks = tokens_for_metric(block_text, lang)
    if not toks:
        return IGNORE, 0.0
    hits = sum((Counter(toks) & gold_counter).values())
    recall = hits / len(toks)
    if recall >= 0.65:
        return POS, recall
    if recall <= 0.2:
        return NEG, recall
    return IGNORE, recall


def page_rows(html: str | bytes, url: str | None, labels: dict, page_id: str, group: str, lang: str) -> dict:
    an = analyze(html, url=url, lang=lang)
    out = {"block": [], "container": [], "title": [], "author": [], "date": [], "page": []}
    if an is None:
        return out
    ctx, blocks = an.ctx, an.blocks
    bnames, brows = F.block_features(ctx)
    cnames, crows = F.container_features(ctx, an.containers)
    site_key = norm_key(an.page.site_name)
    base = {"page_id": page_id, "group": group, "lang": lang}
    gold_body = labels.get("body")
    gold_counter = Counter(tokens_for_metric(gold_body, lang)) if gold_body else None
    gold_total = sum(gold_counter.values()) if gold_counter else 0
    # ---- blocks
    block_label = [IGNORE] * len(blocks)
    if gold_counter and gold_total >= 20:
        pos_runs = []
        for i, b in enumerate(blocks):
            lab, _ = _overlap_label(b.text, gold_counter, lang)
            block_label[i] = lab
            if lab == POS:
                pos_runs.append(i)
        # headings / short lines sandwiched between positive blocks: ignore instead of negative
        for i, b in enumerate(blocks):
            if block_label[i] == NEG and i > 0 and i + 1 < len(blocks):
                if block_label[i - 1] == POS and block_label[i + 1] == POS and (b.heading_level or b.words <= 12):
                    block_label[i] = IGNORE
    for b, row, lab in zip(blocks, brows, block_label):
        r = dict(row); r.update(base)
        r["label"] = lab
        r["weight"] = 1.0
        r["idx"] = b.idx
        r["words"] = b.words
        out["block"].append(r)
    # ---- containers
    if gold_counter and gold_total >= 20:
        pos_idx = {i for i, l in enumerate(block_label) if l == POS}
        for (el, idxs), row in zip(an.containers, crows):
            toks = []
            for i in idxs:
                toks.extend(tokens_for_metric(blocks[i].text, lang))
            hits = sum((Counter(toks) & gold_counter).values()) if toks else 0
            prec = hits / len(toks) if toks else 0.0
            rec = hits / gold_total
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            lab = POS if f1 >= 0.9 else (NEG if f1 <= 0.6 else IGNORE)
            # a container holding (almost) all positive blocks but also lots of junk is a negative
            if lab == POS and len(idxs) > 2 * max(1, len(pos_idx)):
                lab = IGNORE
            r = dict(row); r.update(base)
            r["label"] = lab
            r["weight"] = 1.0 + f1
            r["n_idx"] = len(idxs)
            out["container"].append(r)
    # ---- title candidates
    t = an.cands["title"]
    gold_title = norm_key(labels.get("title") or "")
    if t and gold_title:
        names, rows = title_features(t, ctx, site_key, url)
        for c, row in zip(t, rows):
            k = c.key
            lab = POS if (k == gold_title or (len(gold_title) > 12 and k and (gold_title in k or k in gold_title))) else NEG
            r = dict(row); r.update(base)
            r["label"] = lab
            r["cand_key"] = k[:120]
            out["title"].append(r)
    # ---- author candidates
    a = an.cands["author"]
    gold_authors = {norm_key(n) for n in labels.get("authors") or []}
    gold_authors.discard("")
    if a and gold_authors:
        title_keys = {norm_key(labels.get("title") or "")}
        names, rows = author_features(a, ctx, site_key, title_keys)
        for c, row in zip(a, rows):
            keys_ = {norm_key(n) for n in split_authors(c.value or c.text)}
            lab = POS if keys_ & gold_authors else NEG
            r = dict(row); r.update(base)
            r["label"] = lab
            r["cand_key"] = (c.value or c.text)[:120]
            out["author"].append(r)
    # ---- date candidates
    d = [c for c in an.cands["date"] if c.value]
    gold_date = labels.get("date")
    if d and gold_date:
        names, rows = date_features(d, ctx, int(gold_date[:4]))
        for c, row in zip(d, rows):
            lab = POS if c.value == gold_date else NEG
            r = dict(row); r.update(base)
            r["label"] = lab
            r["cand_key"] = (c.text or "")[:120]
            out["date"].append(r)
    # ---- page
    names, rows = page_features(ctx, an.containers, 0, 0, 0)
    r = dict(rows[0]); r.update(base)
    r["label"] = POS if labels.get("kind", "article") == "article" else NEG
    r["has_body_label"] = 1.0 if gold_body else 0.0
    out["page"].append(r)
    return out


def build(labels_path: str, raw_dir: str, out_dir: str, max_pages: int | None = None, min_body_tokens: int = 20,
          progress=None, log=print) -> dict:
    """Read labels.jsonl (+ raw HTML) and write per-head parquet files. Returns row counts."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = {"block": [], "container": [], "title": [], "author": [], "date": [], "page": []}
    counts = Counter()
    lines = []
    for lp in str(labels_path).split(","):
        if Path(lp).exists():
            lines.extend(Path(lp).read_text(encoding="utf-8").split("\n"))
        else:
            print(f"label file not found (skipped): {lp}")
    total_lines = sum(1 for l in lines if l.strip())
    log(f"features: building rows from {total_lines:,} labelled pages (each page becomes block, container and metadata rows)")
    for n, line in enumerate(lines):
        if not line.strip():
            continue
        if progress and n and n % 100 == 0:
            progress(n / max(1, total_lines), f"features {n:,}/{total_lines:,} pages")
            log(f"  features: {n:,}/{total_lines:,} pages · {counts['block']:,} block rows · {counts['container']:,} container rows")
        try:
            lab = json.loads(line)
        except json.JSONDecodeError:
            print("skipping malformed label line")
            continue
        if max_pages and n >= max_pages:
            break
        from .feeds import read_page

        html = read_page(raw_dir, lab["file"])
        lang = lab.get("lang") or "en"
        group = registrable(lab.get("host") or "")
        try:
            r = page_rows(html, lab.get("url"), lab, page_id=lab["file"], group=group, lang=lang)
        except Exception as e:  # noqa: BLE001
            print("row error", lab.get("url"), type(e).__name__, e)
            continue
        counts["pages"] += 1
        for k, v in r.items():
            rows[k].extend(v)
            counts[k] += len(v)
    for k, v in rows.items():
        if not v:
            continue
        df = pd.DataFrame(v)
        # keep a stable column order: features first, meta last
        df.to_parquet(out / f"{k}.parquet", index=False)
    print("rows:", dict(counts))
    return dict(counts)


def load_rows(data_dir: str, head: str) -> pd.DataFrame:
    p = Path(data_dir) / f"{head}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()
