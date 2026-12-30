"""Metadata candidates (title / authors / publication date) from head fields, JSON-LD, microdata and visible text."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

import regex as _rx

from .dates import DateCandidate, parse_dates
from .features import _PRICE
from .html import local
from .text import key as norm_key

_AUTHOR_BY = _rx.compile(r"^\s*(by|written by|posted by|words by|نویسنده|نوشته[\s\-–]*شده|نوشته|مترجم|گزارش|گذارش|作者|文[:＝=]|撰文|筆者|書いた人|記者|取材)\b?\s*[:：\-–—]?\s*", _rx.I)
_AUTHOR_KEYS = ("author", "authors", "article:author", "dc.creator", "dcterms.creator", "parsely-author", "sailthru.author",
                "citation_author", "bmon:author", "author_name", "author-name", "creatur", "written_by", "postedby")
_DATE_KEYS = ("article:published_time", "datepublished", "publishdate", "pubdate", "dc.date", "dcterms.issued", "datecreated",
              "parsely-pub-date", "sailthru.date", "article.published", "publication_date", "publish_date", "date_published",
              "dateposted", "date_publication", "date.publication", "published", "release_date", "datePosted")
_MOD_KEYS = ("datemodified", "article:modified_time", "dcterms.modified", "date_updated", "dateupdated", "lastupdated",
             "sailthru.last_modified", "modified_time", "updated", "last-modified", "dc.date.modified")
_URL_DATE = re.compile(r"/((?:19|20)\d{2})[/-](\d{1,2})[/-](\d{1,2})(?:[/-_.~%]|$)")
_PROFILE_HREF = _rx.compile(r"/(author|authors|writer|writers|columnist|journalist|reporter|contributors?|profile|users?|bloggers?|نویسنده|者)[-_/]|/by/|@(?:twitter|x\.com|bsky|mastodon)|نویسنده", _rx.I)
_ROLE_WORDS = _rx.compile(r"\b(staff|editor|editors|editorial|news desk|newsroom|reporter|bureau|correspondent|freelance|admin| administrator|team|گزارشگر|خبرنگار|تحریریه|دبیر|ویراستار|میزبان|نویسنده|مترجم|編集部|記者|ニュース|プレスリリース)\b", _rx.I)
_SPLIT = re.compile(r"\s*(?:,|;|،|؛|、|\band\b|\bو\b|•|·| & |\s/\s|\|)\s*", re.I)


@dataclass
class Cand:
    field: str
    text: str
    value: str | None = None
    sources: set = field(default_factory=set)
    elem: object | None = None
    block_idx: int = -1
    hidden: bool = False
    extra: dict = field(default_factory=dict)
    href: str | None = None

    @property
    def key(self) -> str:
        return norm_key(self.text)


def _jsonld_values(d: dict, names: tuple):
    for n in names:
        if n in d:
            yield n, d[n]


def _jsonld_author_names(v) -> list[tuple[str, str]]:
    """Return [(name, kind)] from a JSON-LD author value (Person / Organization / list / plain string)."""
    out = []
    items = v if isinstance(v, list) else [v]
    for it in items:
        if isinstance(it, str):
            out.append((it, "str"))
        elif isinstance(it, dict):
            nm = it.get("name") or it.get("alternateName")
            if isinstance(nm, str) and nm.strip():
                kind = "person" if str(it.get("@type", "")).lower() == "person" else ("org" if "organization" in str(it.get("@type", "")).lower() else "node")
                out.append((nm, kind))
            elif it.get("sameAs") or it.get("url"):
                u = it.get("sameAs") or it.get("url")
                if isinstance(u, str):
                    out.append((u.rsplit("/", 1)[-1].replace("-", " ").strip(), "url"))
    return out


def collect(page, blocks, lang: str, url: str | None) -> dict[str, list[Cand]]:
    titles: dict[str, Cand] = {}
    authors: dict[str, Cand] = {}
    dates: dict[str, Cand] = {}

    def add(store, text, source, value=None, elem=None, block_idx=-1, hidden=False, href=None, **extra):
        text = (text or "").strip()
        if not text or len(text) > 600:
            return None
        k = norm_key(text) or text[:80]
        c = store.get(k)
        if c is None:
            c = Cand(field="title" if store is titles else ("author" if store is authors else "date"), text=text)
            store[k] = c
        c.sources.add(source)
        if value is not None and c.value is None:
            c.value = value
        if elem is not None and c.elem is None:
            c.elem, c.block_idx, c.hidden = elem, block_idx, hidden
        if href and not c.href:
            c.href = href
        for kk, vv in extra.items():
            c.extra.setdefault(kk, vv)
        return c

    m = page.meta_first
    # ---- titles
    og = m("og:title")
    if og:
        add(titles, og, "og:title")
    tt = m("twitter:title")
    if tt:
        add(titles, tt, "twitter:title")
    for d in page.jsonld:
        for n, v in _jsonld_values(d, ("headline", "name")):
            if isinstance(v, str) and v.strip():
                add(titles, v, "jsonld:" + n)
    if page.title_text:
        add(titles, page.title_text, "title")
        parts = [p.strip() for p in re.split(r"\s*[|–—«»•·]\s*|\s*::\s*|\s+-\s+|\s*/\s+(?=\S)", page.title_text) if p.strip()]
        if len(parts) > 1:
            site_key = norm_key(page.site_name)
            parts_nos = [p for p in parts if norm_key(p) != site_key] or parts
            if len(parts_nos) > 1:
                add(titles, parts_nos[0], "title:first")
                add(titles, parts_nos[-1], "title:last")
            elif parts_nos:
                add(titles, parts_nos[0], "title:only")
    if m("title") and m("title") != page.title_text:
        add(titles, m("title"), "meta:title")
    for b in blocks:
        if b.heading_level in (1, 2) and b.words <= 40:
            add(titles, b.text, f"h{b.heading_level}", elem=b.elem, block_idx=b.idx, hidden=b.hidden)
        if b.itemprop.lower() == "headline" and b.words <= 60:
            add(titles, b.text, "itemprop:headline", elem=b.elem, block_idx=b.idx, hidden=b.hidden)
    # ---- authors
    for d in page.jsonld:
        for n, v in _jsonld_values(d, ("author", "creator", "writer")):
            for nm, kind in _jsonld_author_names(v):
                add(authors, nm, f"jsonld:{kind}")
    for k in _AUTHOR_KEYS:
        for v in page.meta.get(k, []):
            if v.strip():
                add(authors, v, "meta:author")
    for b in blocks:
        ip = b.itemprop.lower()
        if ip in ("author", "creator", "writer"):
            add(authors, b.text, "itemprop:author", elem=b.elem, block_idx=b.idx, hidden=b.hidden)
        cls = b.cls
        if _rx.search(r"author|byline|writer|نویسنده|مترجم|作者|筆者|書いた人", cls, _rx.I) and b.words <= 12:
            add(authors, _strip_by(b.text), "cls:author", elem=b.elem, block_idx=b.idx, hidden=b.hidden)
        if _AUTHOR_BY.match(b.text) and b.words <= 15:
            add(authors, _strip_by(b.text), "by:prefix", elem=b.elem, block_idx=b.idx, hidden=b.hidden)
        if b.links and _PROFILE_HREF.search(_hrefs(b.elem)):
            txt = _strip_by(b.text)
            if 1 <= len(txt.split()) <= 6:
                add(authors, txt, "href:profile", elem=b.elem, block_idx=b.idx, hidden=b.hidden, href=_hrefs(b.elem))
    # short letter-only blocks near the h1 / first date (visible bylines without class hints)
    anchor_idx = [b.idx for b in blocks if b.heading_level == 1][:2]
    for b in blocks:
        if anchor_idx and b.words and 1 <= b.words <= 5 and b.link_density < 0.9 and _rx.fullmatch(r"[\p{L}\p{M}\s.'’\-]+", b.text.strip()) \
                and min(abs(b.idx - a) for a in anchor_idx) <= 4 and b.heading_level == 0:
            add(authors, _strip_by(b.text), "visible:short", elem=b.elem, block_idx=b.idx, hidden=b.hidden)
    # ---- dates
    for d in page.jsonld:
        for n in _jsonld_values(d, ("datePublished", "dateCreated")):
            if isinstance(n[1], str):
                c = add(dates, n[1].strip(), f"jsonld:{n[0]}")
                if c:
                    c.extra["dc"] = _best_date(n[1], lang)
        for n in ("dateModified",):
            v = d.get(n)
            if isinstance(v, str):
                c = add(dates, v.strip(), f"jsonld:{n}")
                if c:
                    c.extra["dc"] = _best_date(v, lang)
    for k in _DATE_KEYS:
        for v in page.meta.get(k, []):
            c = add(dates, v.strip(), "meta:published")
            if c:
                c.extra["dc"] = _best_date(v, lang)
    for k in _MOD_KEYS:
        for v in page.meta.get(k, []):
            c = add(dates, v.strip(), "meta:modified")
            if c:
                c.extra["dc"] = _best_date(v, lang)
    for b in blocks:
        if b.datetime:
            c = add(dates, b.text or b.datetime, "time:datetime", elem=b.elem, block_idx=b.idx, hidden=b.hidden)
            if c:
                c.extra["dc"] = _best_date(b.datetime, lang)
                c.value = c.extra["dc"].iso_date if c.extra["dc"] else None
        elif local(b.elem.tag) == "time" or b.itemprop.lower() in ("datepublished", "datemodified", "datecreated", "pubdate"):
            c = add(dates, b.text, "time:text", elem=b.elem, block_idx=b.idx, hidden=b.hidden)
            if c:
                c.extra["dc"] = _best_date(b.text, lang)
        if b.words <= 16 and (b.words >= 2 or b.text.strip()):
            dc = _best_date(b.text, lang)
            if dc and dc.iso_date and dc.precision == "day" and dc.score >= 0.85:
                src = "cls:date" if _rx.search(r"\bdate|time|pubdate|publish|timestamp|تاریخ|زمان|公開|投稿|日付", b.cls, _rx.I) else "visible:text"
                c = add(dates, b.text, src, elem=b.elem, block_idx=b.idx, hidden=b.hidden)
                if c:
                    c.extra.setdefault("dc", dc)
    if url:
        mm = _URL_DATE.search(url)
        if mm:
            y, mo, dd = mm.group(1), mm.group(2), mm.group(3)
            c = add(dates, f"{y}-{int(mo):02d}-{int(dd):02d}", "url:path")
            if c:
                from .dates.common import iso

                c.value = iso(int(y), int(mo), int(dd))
                c.extra["dc"] = DateCandidate(iso_date=c.value, score=0.3, raw=c.text, rule="url.path")
    # fill value for date candidates
    for c in dates.values():
        dc = c.extra.get("dc") or _best_date(c.text, lang)
        c.extra["dc"] = dc
        c.value = dc.iso_date if dc else None
    for c in authors.values():
        c.value = _clean_name(c.text)
    return {"title": list(titles.values()), "author": list(authors.values()), "date": list(dates.values())}


def _best_date(text: str, lang: str) -> DateCandidate | None:
    cands = [c for c in parse_dates(text, lang=lang) if c.iso_date and not c.relative]
    if not cands:
        return None
    return max(cands, key=lambda c: (c.precision == "day", c.score))


def _strip_by(s: str) -> str:
    return _AUTHOR_BY.sub("", s).strip(" :-–—") or s


def _clean_name(s: str) -> str:
    s = _strip_by(s)
    return re.sub(r"\s+", " ", s).strip(" ,;،")[:120]


def split_authors(s: str) -> list[str]:
    s = _clean_name(s)
    if not s:
        return []
    if len(s.split()) <= 2 and not _SPLIT.search(s):
        return [s]
    parts = [p.strip(" .") for p in _SPLIT.split(s)]
    parts = [p for p in parts if p and norm_key(p)]
    return parts or [s]


def _hrefs(el) -> str:
    return " ".join((a.get("href") or "") for a in el.iter("a"))


# ---------------------------------------------------------------- candidate features
def _flags(el):
    out = {"header": 0.0, "footer": 0.0, "nav": 0.0, "aside": 0.0, "article": 0.0, "main": 0.0}
    p = el.getparent() if el is not None else None
    while p is not None:
        t = local(p.tag)
        if t in out:
            out[t] = 1.0
        p = p.getparent()
    return out


def _common(f: dict, c: Cand, cands: list[Cand], n_blocks: int):
    f["len_log"] = math.log1p(len(c.text))
    f["n_words_log"] = math.log1p(len(c.text.split()))
    f["has_digit"] = 1.0 if any(ch.isdigit() for ch in c.text) else 0.0
    f["eq_other_count_log"] = math.log1p(sum(1 for o in cands if o is not c and o.key == c.key))
    f["hidden"] = 1.0 if c.hidden else 0.0
    f["visible"] = 1.0 if c.elem is not None else 0.0
    f["pos_norm"] = c.block_idx / max(1, n_blocks - 1) if c.block_idx >= 0 and n_blocks > 1 else 0.0
    f["has_node"] = 1.0 if c.block_idx >= 0 else 0.0
    for k, v in _flags(c.elem).items():
        f["in_" + k] = v


_TITLE_SRC = ("og:title", "twitter:title", "jsonld:headline", "jsonld:name", "title", "title:first", "title:last",
              "title:only", "meta:title", "h1", "h2", "itemprop:headline")


def title_features(cands: list[Cand], ctx, site_key: str, url: str | None) -> tuple[list[str], list[dict]]:
    from .text import tokens_for_metric

    slug = set()
    if url:
        path = url.split("#")[0].split("?")[0].rstrip("/").rsplit("/", 1)[-1]
        slug = set(tokens_for_metric(path.replace("-", " ").replace("_", " "), "en"))
    rows = []
    for c in cands:
        f: dict = {}
        for s in _TITLE_SRC:
            f["src_" + s.replace(":", "_")] = 1.0 if s in c.sources else 0.0
        f["n_sources_log"] = math.log1p(len(c.sources))
        _common(f, c, cands, ctx.n)
        f["has_separator"] = 1.0 if re.search(r"\s[|–—»•·:]\s|\s-\s", c.text) else 0.0
        f["starts_upper"] = 1.0 if c.text[:1].isupper() else 0.0
        words = c.text.split()
        f["title_case_ratio"] = sum(1 for w in words if w[:1].isupper()) / max(1, len(words)) if words and _rx.search(r"[A-Za-z]", c.text) else 0.0
        f["is_site_name"] = 1.0 if c.key and c.key == site_key else 0.0
        f["eq_h1"] = 1.0 if any("h1" in o.sources and o.key == c.key for o in cands) else 0.0
        f["eq_og_title"] = 1.0 if any("og:title" in o.sources and o.key == c.key for o in cands) else 0.0
        f["in_og_title"] = 1.0 if (c.key and any("og:title" in o.sources and c.key in o.key and len(c.key) > 8 for o in cands)) else 0.0
        f["long"] = 1.0 if len(c.text) > 100 else 0.0
        f["slug_overlap"] = (len(slug & set(tokens_for_metric(c.text, "en"))) / len(slug)) if slug else 0.0
        f["latin_ratio"] = len(_rx.findall(r"[A-Za-z]", c.text)) / max(1, len(c.text))
        f["cjk_ratio"] = len(_rx.findall(r"[\u3040-\u30ff\u3400-\u9fff]", c.text)) / max(1, len(c.text))
        f["arabic_ratio"] = len(_rx.findall(r"[\u0600-\u06ff]", c.text)) / max(1, len(c.text))
        rows.append(f)
    names = list(rows[0].keys()) if rows else []
    return names, rows


_AUTHOR_SRC = ("jsonld:person", "jsonld:org", "jsonld:node", "jsonld:str", "jsonld:url", "meta:author", "itemprop:author",
               "cls:author", "by:prefix", "href:profile", "visible:short")


def author_features(cands: list[Cand], ctx, site_key: str, title_keys: set) -> tuple[list[str], list[dict]]:
    rows = []
    for c in cands:
        f: dict = {}
        for s in _AUTHOR_SRC:
            f["src_" + s.replace(":", "_")] = 1.0 if s in c.sources else 0.0
        f["n_sources_log"] = math.log1p(len(c.sources))
        _common(f, c, cands, ctx.n)
        nw = len(c.value.split()) if c.value else len(c.text.split())
        f["n_words_2_4"] = 1.0 if 2 <= nw <= 4 else 0.0
        f["n_words_1"] = 1.0 if nw == 1 else 0.0
        f["n_words_gt_6"] = 1.0 if nw > 6 else 0.0
        f["has_year"] = 1.0 if re.search(r"(19|20)\d{2}|[۰-۹]{4}", c.text) else 0.0
        f["is_site_name"] = 1.0 if c.key and c.key == site_key else 0.0
        f["in_title"] = 1.0 if c.key and any(c.key in k for k in title_keys) else 0.0
        f["by_prefix"] = 1.0 if _AUTHOR_BY.match(c.text) else 0.0
        f["role_word"] = 1.0 if _ROLE_WORDS.search(c.text) else 0.0
        f["n_separators_log"] = math.log1p(len(_SPLIT.findall(c.text)))
        f["profile_href"] = 1.0 if (c.href and _PROFILE_HREF.search(c.href)) else 0.0
        f["ends_punct"] = 1.0 if c.text.rstrip()[-1:] in ".!?" else 0.0
        f["has_handle"] = 1.0 if "@" in c.text else 0.0
        f["letters_only"] = 1.0 if _rx.fullmatch(r"[\p{L}\p{M}\s.'’\-]+", c.value or c.text) else 0.0
        f["latin_ratio"] = len(_rx.findall(r"[A-Za-z]", c.text)) / max(1, len(c.text))
        f["cjk_ratio"] = len(_rx.findall(r"[\u3040-\u30ff\u3400-\u9fff]", c.text)) / max(1, len(c.text))
        f["arabic_ratio"] = len(_rx.findall(r"[\u0600-\u06ff]", c.text)) / max(1, len(c.text))
        f["n_authors_log"] = math.log1p(len(split_authors(c.text)))
        rows.append(f)
    names = list(rows[0].keys()) if rows else []
    return names, rows


_DATE_SRC = ("jsonld:datePublished", "jsonld:dateCreated", "jsonld:dateModified", "meta:published", "meta:modified",
             "time:datetime", "time:text", "cls:date", "visible:text", "url:path")


def date_features(cands: list[Cand], ctx, current_year: int) -> tuple[list[str], list[dict]]:
    rows = []
    years = Counter()
    for c in cands:
        dc = c.extra.get("dc")
        if dc and dc.iso_date:
            years[dc.iso_date[:4]] += 1
    common_year = years.most_common(1)[0][0] if years else None
    for c in cands:
        f: dict = {}
        for s in _DATE_SRC:
            f["src_" + s.replace(":", "_")] = 1.0 if s in c.sources else 0.0
        f["n_sources_log"] = math.log1p(len(c.sources))
        _common(f, c, cands, ctx.n)
        dc: DateCandidate | None = c.extra.get("dc")
        f["parsed"] = 1.0 if dc and dc.iso_date else 0.0
        f["prec_day"] = 1.0 if dc and dc.precision == "day" else 0.0
        f["prec_month"] = 1.0 if dc and dc.precision == "month" else 0.0
        f["prec_year"] = 1.0 if dc and dc.precision == "year" else 0.0
        f["parse_score"] = dc.score if dc else 0.0
        f["calendar_jalali"] = 1.0 if dc and dc.calendar == "jalali" else 0.0
        f["calendar_hijri"] = 1.0 if dc and dc.calendar == "hijri" else 0.0
        f["relative"] = 1.0 if dc and dc.relative else 0.0
        y = int(dc.iso_date[:4]) if dc and dc.iso_date else 0
        f["year_offset"] = (current_year - y) if y else 0.0
        f["year_future"] = 1.0 if y > current_year else 0.0
        f["year_agrees"] = 1.0 if (y and common_year and str(y) == common_year) else 0.0
        f["eq_other_count_log"] = math.log1p(sum(1 for o in cands if o is not c and o.value and o.value == c.value))
        f["has_time"] = 1.0 if (dc and dc.iso_time) else 0.0
        f["text_len_log"] = math.log1p(len(c.text))
        rows.append(f)
    names = list(rows[0].keys()) if rows else []
    return names, rows


def page_features(ctx, containers, n_forms: int, n_buttons: int, n_inputs: int) -> tuple[list[str], list]:
    blocks = ctx.blocks
    f: dict = {}
    f["doc_words_log"] = math.log1p(ctx.total_words)
    f["n_blocks_log"] = math.log1p(ctx.n)
    f["doc_link_density"] = ctx.total_link_words / ctx.total_words
    f["longest_words_log"] = math.log1p(max(ctx.words) if ctx.words else 0)
    f["longest_frac"] = (max(ctx.words) if ctx.words else 0) / ctx.total_words
    f["n_p_log"] = math.log1p(sum(1 for b in blocks if b.tag == "p"))
    f["n_h1_log"] = math.log1p(sum(1 for b in blocks if b.heading_level == 1))
    f["n_headings_log"] = math.log1p(sum(1 for b in blocks if b.heading_level))
    f["n_li_log"] = math.log1p(sum(1 for b in blocks if b.tag == "li"))
    f["n_li_frac"] = sum(1 for b in blocks if b.tag == "li") / max(1, ctx.n)
    f["frac_linked_blocks"] = sum(1 for b in blocks if b.words and b.link_density > 0.5) / max(1, ctx.n)
    f["frac_short"] = sum(1 for b in blocks if b.words < 5) / max(1, ctx.n)
    f["n_price_log"] = math.log1p(sum(1 for b in blocks if _PRICE.search(b.text)))
    f["n_ui_log"] = math.log1p(sum(1 for b in blocks if b.flags.get("in_ui")))
    f["n_forms"] = float(n_forms)
    f["n_buttons_log"] = math.log1p(n_buttons)
    f["n_inputs_log"] = math.log1p(n_inputs)
    f["n_images_log"] = math.log1p(sum(len(b.images) for b in blocks))
    f["og_article"] = 1.0 if ctx.page.og_type in ("article", "blog") else 0.0
    f["og_website"] = 1.0 if ctx.page.og_type == "website" else 0.0
    f["og_product"] = 1.0 if ctx.page.og_type == "product" else 0.0
    f["jsonld_article"] = 1.0 if ctx.jsonld_article_types else 0.0
    f["jsonld_product"] = 1.0 if any(str(d.get("@type", "")).lower() in ("product", "productgroup", "offer", "service", "itemlist") for d in ctx.page.jsonld) else 0.0
    f["n_meta_dates"] = float(ctx.n_meta_dates > 0)
    f["n_meta_authors"] = float(ctx.n_meta_authors > 0)
    f["has_h1"] = 1.0 if ctx.h1_idx >= 0 else 0.0
    f["title_is_site"] = 1.0 if (ctx.title_key and ctx.site_key and ctx.title_key == ctx.site_key) else 0.0
    f["lang_fa"] = 1.0 if ctx.lang == "fa" else 0.0
    f["lang_ja"] = 1.0 if ctx.lang == "ja" else 0.0
    f["doc_cjk_ratio"] = ctx.doc_cjk_ratio
    f["doc_ar_ratio"] = ctx.doc_ar_ratio
    f["dir_rtl"] = 1.0 if ctx.page.dir == "rtl" else 0.0
    f["mean_words_long"] = math.log1p(sum(ctx.words[i] for i in range(ctx.n) if ctx.words[i] >= 30)) - math.log1p(sum(1 for w in ctx.words if w >= 30))
    return list(f.keys()), [f]
