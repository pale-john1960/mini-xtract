"""The extraction pipeline: HTML -> blocks -> features -> model/heuristic decisions -> structured article."""
from __future__ import annotations

import datetime as _dt
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np

from . import features as F
from .blocks import Block, extract_blocks
from .html import parse_html
from .metadata import author_features, collect, date_features, page_features, split_authors, title_features
from .model import Model, load_model
from .text import clean_text, count_cjk, count_words, detect_language, key as norm_key

_SENT_END = re.compile(r"[.!?,。！？…]")


@dataclass
class Analysis:
    page: object
    blocks: list
    ctx: F.PageContext
    containers: list
    cands: dict
    lang: str
    block_rows: list = field(default_factory=list)
    block_names: list = field(default_factory=list)
    cont_rows: list = field(default_factory=list)
    cont_names: list = field(default_factory=list)


def analyze(html, url=None, lang=None) -> Analysis | None:
    page = parse_html(html, url=url)
    if page is None:
        return None
    blocks = extract_blocks(page.body)
    visible_text = " ".join(b.text for b in blocks if not b.hidden)[:20000] or " ".join(b.text for b in blocks)[:20000]
    lang = lang or detect_language(visible_text, page.lang_hints)
    ctx = F.PageContext(page, blocks, lang)
    containers = F.build_containers(blocks, page.body)
    cands = collect(page, blocks, lang, url)
    return Analysis(page=page, blocks=blocks, ctx=ctx, containers=containers, cands=cands, lang=lang)


# ---------------------------------------------------------------- body selection
def _heuristic_block_scores(an: Analysis) -> np.ndarray:
    out = np.zeros(len(an.blocks))
    for i, b in enumerate(an.blocks):
        if b.hidden or b.words == 0:
            continue
        s = math.log1p(b.words) * (1.0 - b.link_density) ** 2
        if b.words < 15:
            s *= 0.3
        chrome = sum(1 for k in ("comment", "nav", "sidebar", "footer", "share", "subscribe", "related", "promo", "cookie", "pager") if F.class_flags(b.cls).get(k))
        if chrome:
            s *= 0.1 ** min(2, chrome)
        if b.flags.get("in_nav") or b.flags.get("in_footer"):
            s *= 0.1
        if b.heading_level:
            s *= 1.2
        out[i] = s
    return out


def hmm_smooth(logits: np.ndarray, p_stay1: float = 0.97, p_stay0: float = 0.95) -> np.ndarray:
    """Posterior P(content block) under a 2-state HMM with sticky transitions (forward-backward, log domain)."""
    n = len(logits)
    if n == 0:
        return logits
    e = np.clip(logits, -8, 8)
    ll1 = -np.logaddexp(0.0, -e)  # log sigmoid(e)
    ll0 = -np.logaddexp(0.0, e)   # log sigmoid(-e)
    a00, a01 = math.log(p_stay0), math.log(1 - p_stay0)
    a10, a11 = math.log(1 - p_stay1), math.log(p_stay1)
    f0 = np.empty(n); f1 = np.empty(n); b0 = np.zeros(n); b1 = np.zeros(n)
    f0[0] = math.log(0.5) + ll0[0]
    f1[0] = math.log(0.5) + ll1[0]
    for i in range(1, n):
        f0[i] = ll0[i] + np.logaddexp(f0[i - 1] + a00, f1[i - 1] + a10)
        f1[i] = ll1[i] + np.logaddexp(f0[i - 1] + a01, f1[i - 1] + a11)
    for i in range(n - 2, -1, -1):
        b0[i] = np.logaddexp(a00 + ll0[i + 1] + b0[i + 1], a01 + ll1[i + 1] + b1[i + 1])
        b1[i] = np.logaddexp(a10 + ll0[i + 1] + b0[i + 1], a11 + ll1[i + 1] + b1[i + 1])
    return np.exp(f1 + b1 - np.logaddexp(f0[n - 1], f1[n - 1]))


def select_body(an: Analysis, model: Model | None) -> tuple[np.ndarray, float, dict]:
    """Return (posterior per block, confidence, info)."""
    n = len(an.blocks)
    if n == 0:
        return np.zeros(0), 0.0, {"method": "empty"}
    hs = _heuristic_block_scores(an)
    info: dict = {"method": "heuristic"}
    logits = None
    if model is not None and model.has("body") and model.has("container"):
        an.block_names, an.block_rows = F.block_features(an.ctx)
        an.cont_names, an.cont_rows = F.container_features(an.ctx, an.containers)
        pb = model.predict("body", an.block_rows, an.block_names)
        pc = model.predict("container", an.cont_rows, an.cont_names)
        # container prior: best container by probability (ties -> more words)
        words = np.array([sum(an.ctx.words[i] for i in idxs) for _, idxs in an.containers])
        order = np.lexsort((-words, -pc))
        best = an.containers[order[0]][0]
        inside = np.array([_is_within(b.elem, best) for b in an.blocks])
        info.update({"method": "model", "container_p": float(pc[order[0]]), "container_tag": an.containers[order[0]][0].tag if isinstance(an.containers[order[0]][0].tag, str) else "?"})
        logits = np.log(np.clip(pb, 1e-6, 1 - 1e-6) / np.clip(1 - pb, 1e-6, 1))
        logits[~inside] -= 4.0
        post = hmm_smooth(logits)
        info["block_p"] = pb
        sel_words = sum(b.words for i, b in enumerate(an.blocks) if post[i] >= 0.5)
        if sel_words < 20:  # model found (almost) nothing -> fall back to the density heuristic
            hs_post = _heuristic_post(an, hs)
            if sum(b.words for i, b in enumerate(an.blocks) if hs_post[i] >= 0.5) > sel_words:
                info["method"] = "heuristic(model-empty)"
                post = hs_post
    else:
        # heuristic: pick the container with the best summed score, then threshold relative to its best block
        cs = []
        for el, idxs in an.containers:
            tot = hs[idxs].sum()
            lw = sum(an.blocks[i].link_words for i in idxs)
            w = max(1, sum(an.blocks[i].words for i in idxs))
            cs.append(tot * (1.0 - lw / w) * (1.0 if len(idxs) > 1 else 0.6))
        post = _heuristic_post(an, hs)
        info["container_tag"] = _heuristic_container(an, hs).tag
    conf = float(np.average(post, weights=np.maximum(1, [b.words for b in an.blocks]))) if n else 0.0
    return post, conf, info


def _heuristic_container(an: Analysis, hs: np.ndarray):
    cs = []
    for el, idxs in an.containers:
        tot = hs[idxs].sum()
        lw = sum(an.blocks[i].link_words for i in idxs)
        w = max(1, sum(an.blocks[i].words for i in idxs))
        cs.append(tot * (1.0 - lw / w) * (1.0 if len(idxs) > 1 else 0.6))
    return an.containers[int(np.argmax(cs))][0]


def _heuristic_post(an: Analysis, hs: np.ndarray) -> np.ndarray:
    best = _heuristic_container(an, hs)
    inside = np.array([_is_within(b.elem, best) for b in an.blocks])
    logits = np.where(inside, (hs - 0.35 * hs.max()) * 6.0, -6.0)
    return hmm_smooth(logits)


def _is_within(elem, ancestor) -> bool:
    a = elem
    while a is not None:
        if a is ancestor:
            return True
        a = a.getparent()
    return False


def _cleanup_selection(an: Analysis, post: np.ndarray, title_key: str, site_key: str) -> list[Block]:
    selected = [i for i, p in enumerate(post) if p >= 0.5]
    blocks = an.blocks
    keep = []
    for i in selected:
        b = blocks[i]
        if b.hidden or not b.text.strip():
            continue
        k = norm_key(b.text)
        if k and (k == title_key or k == site_key):
            continue
        if b.words <= 6 and post[i] < 0.9 and (b.link_density > 0.6 or F._BOILER_FA.match(b.text.strip()) or F._BOILER_JA.match(b.text.strip()) or F._BOILER_EN.match(b.text.strip())):
            continue
        keep.append(i)
    # gap filling: short/linked paragraphs between selected blocks are usually part of the article
    # (lead sentences with an agency link, one-line paragraphs, sub-headings)
    if keep:
        filled = []
        for j, i in enumerate(keep):
            if j > 0:
                prev = keep[j - 1]
                for g in range(prev + 1, i):
                    gb = blocks[g]
                    if gb.hidden or gb.words < 2 or g - prev > 2 or i - prev > 4 or post[g] < 0.15:
                        continue
                    if gb.words < 4 and (count_cjk(gb.text) >= gb.words or gb.newlines):
                        continue  # tiny CJK lines (captions, ad labels) are safer to skip
                    if gb.link_density > 0.6 and gb.words > 12:
                        continue
                    cf = F.class_flags(gb.cls)
                    if sum(1 for k in ("comment", "share", "subscribe", "related", "promo", "cookie", "pager", "nav", "sidebar") if cf.get(k)) >= 2:
                        continue
                    if F._BOILER_FA.match(gb.text.strip()) or F._BOILER_JA.match(gb.text.strip()) or F._BOILER_EN.match(gb.text.strip()):
                        continue
                    filled.append(g)
        keep = sorted(set(keep) | set(filled))
    # drop a trailing run of short/link-heavy blocks (share bars, related links)
    while keep:
        b = blocks[keep[-1]]
        if b.words <= 8 and b.link_density > 0.3:
            keep.pop()
        else:
            break
    return [blocks[i] for i in keep]


def _stitch(blocks: list[Block]) -> str:
    paras = []
    for b in blocks:
        t = b.text.strip()
        if not t:
            continue
        if b.tag == "#br" or b.newlines:
            t = re.sub(r"[ \t]*\n[ \t]*", "\n", t)
        if paras and paras[-1] == t:
            continue
        paras.append(t)
    return "\n\n".join(paras)


# ---------------------------------------------------------------- metadata decisions
def _pick_by_heuristic(cands, kind, an: Analysis):
    if not cands:
        return None
    if kind == "title":
        order = ["og:title", "jsonld:headline", "h1", "twitter:title", "jsonld:name", "title:first", "title:only", "title:last", "meta:title", "h2", "itemprop:headline", "title"]
    elif kind == "author":
        order = ["jsonld:person", "jsonld:org", "jsonld:str", "meta:author", "itemprop:author", "cls:author", "by:prefix", "href:profile", "visible:short"]
    else:
        order = ["jsonld:datePublished", "meta:published", "time:datetime", "jsonld:dateCreated", "time:text", "cls:date", "visible:text", "jsonld:dateModified", "meta:modified", "url:path"]
    best, best_rank = None, 10 ** 6
    for c in cands:
        rank = min((order.index(s) for s in c.sources if s in order), default=10 ** 6 - 1)
        if rank < best_rank and (kind != "date" or c.value):
            best, best_rank = c, rank
    return best


def decide_metadata(an: Analysis, model: Model | None, current_year: int) -> dict:
    page, cands = an.page, an.cands
    site_key = norm_key(page.site_name)
    out = {"title": None, "authors": [], "publishedAt": None, "publishedAtRaw": None, "datePrecision": None, "dateApproximate": False}
    # title
    t = cands["title"]
    if t:
        if model is not None and model.has("title"):
            names, rows = title_features(t, an.ctx, site_key, page.url)
            p = model.predict("title", rows, names)
            c = t[int(np.argmax(p))]
        else:
            c = _pick_by_heuristic(t, "title", an)
        if c:
            out["title"] = clean_text(c.text)
    # authors
    a = cands["author"]
    if a:
        title_keys = {norm_key(out["title"] or "")} | {c.key for c in t if "og:title" in c.sources}
        if model is not None and model.has("author"):
            names, rows = author_features(a, an.ctx, site_key, title_keys)
            p = model.predict("author", rows, names)
            chosen = [c for c, pp in zip(a, p) if pp >= 0.5]
            if not chosen and p.max() >= 0.3:
                chosen = [a[int(np.argmax(p))]]
        else:
            chosen = [_pick_by_heuristic(a, "author", an)] if a else []
        names_out: list[str] = []
        for c in chosen:
            if c is None or not c.value:
                continue
            if c.key and (c.key == site_key or any(c.key == tk for tk in title_keys if tk)):
                continue
            for nm in split_authors(c.value):
                if nm and nm not in names_out and norm_key(nm) != site_key:
                    names_out.append(nm)
        out["authors"] = names_out[:6]
    # date
    d = [c for c in cands["date"] if c.value]
    if d:
        if model is not None and model.has("date"):
            names, rows = date_features(d, an.ctx, current_year)
            p = model.predict("date", rows, names)
            c = d[int(np.argmax(p))]
        else:
            c = _pick_by_heuristic(d, "date", an)
        if c and c.value:
            dc = c.extra.get("dc")
            out["publishedAt"] = c.value if dc and dc.precision == "day" else c.value
            out["publishedAtRaw"] = clean_text(c.text)
            out["datePrecision"] = dc.precision if dc else "day"
            out["dateApproximate"] = bool(dc and dc.approximate)
    return out


def decide_is_article(an: Analysis, body_words: int, n_paras: int, model: Model | None) -> tuple[bool, float]:
    page = an.page
    if model is not None and model.has("page"):
        names, rows = page_features(an.ctx, an.containers, 0, 0, 0)
        p = float(model.predict("page", rows, names)[0])
        return p >= 0.5, p
    ctx = an.ctx
    score = 0.0
    if body_words >= 120:
        score += 0.35
    if body_words >= 250:
        score += 0.2
    if n_paras >= 2:
        score += 0.15
    if ctx.jsonld_article_types or page.og_type in ("article", "blog"):
        score += 0.3
    if ctx.h1_idx >= 0:
        score += 0.1
    if page.og_type == "website" and body_words < 250:
        score -= 0.2
    return score >= 0.5, min(1.0, score)


# ---------------------------------------------------------------- public API
def extract(html, url=None, model=None, lang=None, with_markdown: bool = False, with_blocks: bool = False) -> dict | None:
    """Extract a structured article from HTML. `model=False` forces the heuristic path (no model file).

    Returns a dict with the reference-compatible keys isArticle, title, authors, publishedAt, bodyText,
    bodyConfidence plus language, dir, description, siteName, wordCount and debug info.
    """
    if isinstance(model, (str, os.PathLike)):
        model = load_model(str(model)) or False
    if model is None:
        model = load_model()      # trained model if present (None -> heuristic)
    elif model is False:
        model = None              # explicit heuristic mode
    an = analyze(html, url=url, lang=lang)
    if an is None:
        return None
    page = an.page
    post, conf, info = select_body(an, model)
    title_key = norm_key("")
    site_key = norm_key(page.site_name)
    meta = decide_metadata(an, model, _dt.date.today().year)
    title_key = norm_key(meta["title"] or "")
    chosen = _cleanup_selection(an, post, title_key, site_key)
    body = _stitch(chosen)
    words = count_words(body)
    n_paras = max(1, len(chosen))
    is_art, p_art = decide_is_article(an, words, n_paras, model)
    result = {
        "url": url or page.canonical,
        "language": an.lang,
        "dir": page.dir or ("rtl" if an.lang in ("fa", "ar") else "ltr"),
        "isArticle": bool(is_art),
        "isArticleConfidence": round(p_art, 3),
        "title": meta["title"],
        "authors": meta["authors"],
        "publishedAt": meta["publishedAt"],
        "publishedAtRaw": meta["publishedAtRaw"],
        "datePrecision": meta["datePrecision"],
        "dateApproximate": meta["dateApproximate"],
        "bodyText": body,
        "bodyConfidence": round(conf, 3),
        "wordCount": words,
        "description": page.meta_first("description", "og:description", "twitter:description"),
        "siteName": page.site_name or None,
        "images": [im for b in chosen for im in b.images if im.get("src")][:30],
        "debug": {"method": info.get("method"), "container": info.get("container_tag"), "blocks": len(an.blocks),
                  "selected": len(chosen), "containerP": info.get("container_p")},
    }
    if with_markdown:
        from .render import to_markdown

        result["markdown"] = to_markdown(chosen, meta["title"], url)
    if with_blocks:
        sel = {id(b) for b in chosen}
        result["blocks"] = [{"i": b.idx, "tag": b.tag, "words": b.words, "linkDensity": round(b.link_density, 2),
                             "heading": b.heading_level, "selected": id(b) in sel, "p": round(float(post[i]), 3),
                             "text": b.text[:220]} for i, b in enumerate(an.blocks) if b.words]
    return result
