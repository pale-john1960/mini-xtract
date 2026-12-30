"""Lenient HTML parsing, metadata collection (JSON-LD / OpenGraph / meta) and tree cleanup."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import lxml.html
from lxml import etree

from .text import clean_text

_SKIP_TAGS = {"script", "style", "noscript", "template", "iframe", "object", "embed", "applet", "link", "base",
              "meta", "title", "input", "textarea", "select", "option", "optgroup", "param", "source", "track",
              "area", "map", "frame", "frameset", "noframes", "audio", "video", "canvas", "dialog"}
_UI_TAGS = {"button", "label", "summary", "legend", "output", "progress", "meter"}
_INLINE_TAGS = {"a", "abbr", "b", "bdi", "bdo", "big", "cite", "code", "data", "del", "dfn", "em", "font", "i",
                "ins", "kbd", "mark", "nobr", "q", "rb", "rp", "rt", "ruby", "s", "samp", "small", "span", "strike",
                "strong", "sub", "sup", "time", "tt", "u", "var", "wbr", "img", "picture", "svg", "math", "bdi"}
_HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
_BLOCK_TAGS = {"address", "article", "aside", "blockquote", "body", "caption", "center", "col", "colgroup", "dd",
               "details", "dir", "div", "dl", "dt", "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2",
               "h3", "h4", "h5", "h6", "header", "hgroup", "hr", "html", "li", "main", "menu", "nav", "ol", "p",
               "pre", "section", "summary", "table", "tbody", "td", "tfoot", "th", "thead", "tr", "ul", "xmp",
               "listing", "plaintext", "search", "figcaption", "legend", "dialog"}
_SECTIONING = {"nav": "in_nav", "footer": "in_footer", "aside": "in_aside", "header": "in_header", "main": "in_main",
               "article": "in_article", "form": "in_form", "fieldset": "in_form", "table": "in_table",
               "figure": "in_figure", "blockquote": "in_blockquote", "li": "in_li", "dd": "in_dd", "button": "in_button",
               "pre": "in_pre", "td": "in_td", "th": "in_td"}

_HIDDEN_STYLE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0(?![.\d])", re.I)
_HIDDEN_CLASS = re.compile(r"(?:^|[\s_-])(hidden|invisible|sr-only|screen-reader|screen-reader-text|visually-hidden|element-invisible)(?:$|[\s_-])", re.I)
_META_AUTHOR_KEYS = {"author", "authors", "article:author", "dc.creator", "dcterms.creator", "dcterms.author",
                     "parsely-author", "sailthru.author", "citation_author", "twitter:creator", "bmon:author",
                     "author-name", "author_name", "creatur", "written_by", "postedby", "article.author", "wg:author"}
_DATE_PUBLISHED_KEYS = {"article:published_time", "datepublished", "datePublished", "publishdate", "pubdate",
                        "dc.date", "dcterms.issued", "datecreated", "parsely-pub-date", "sailthru.date",
                        "article.published", "publication_date", "publishtime", "publish_date", "date_published",
                        "sailthru.published", "date.publication", "dc.date.issued", "dcterms.date", "published",
                        "release_date", "releaseDate", "dateposted", "datePosted", "article:published"}
_DATE_MODIFIED_KEYS = {"datemodified", "datemodified", "article:modified_time", "dcterms.modified", "last-modified",
                       "updated", "date_updated", "dateupdated", "lastupdated", "sailthru.last_modified", "modified_time"}
_TITLE_KEYS = {"og:title", "twitter:title", "title", "twitter:title_alt", "sailthru.title", "headline"}
_DESC_KEYS = {"description", "og:description", "twitter:description", "sailthru.description", "dc.description"}
_SEPARATORS = re.compile(r"\s*[|–—«»•·::〕】]\s*|\s+-\s+|\s*/\s+(?=\S)")
_JSON_COMMENT = re.compile(r"//[^\n]*$|/\*.*?\*/", re.M | re.S)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


def local(tag) -> str | None:
    """Local name of an lxml tag; None for comments / processing instructions."""
    if not isinstance(tag, str):
        return None
    return tag.rsplit("}", 1)[-1].lower()


def is_hidden(el) -> bool:
    style = el.get("style") or ""
    if "hidden" in el.attrib or el.get("aria-hidden") == "true" or _HIDDEN_STYLE.search(style):
        return True
    cls = f"{el.get('class') or ''} {el.get('id') or ''}"
    return bool(_HIDDEN_CLASS.search(cls))


def class_string(el) -> str:
    """Lower-cased class/id/role/data-*/aria-label/itemprop string used by regex feature flaggers."""
    parts = [el.get("class") or "", el.get("id") or "", el.get("role") or "", el.get("itemprop") or "",
             el.get("aria-label") or "", el.get("data-testid") or "", el.get("data-test") or "",
             el.get("data-component") or "", el.get("data-type") or "", el.get("data-qa") or ""]
    return " ".join(parts).lower()


@dataclass
class Page:
    root: object
    body: object
    url: str | None
    lang_hints: list[str] = field(default_factory=list)
    dir: str | None = None
    title_text: str = ""
    meta: dict[str, list[str]] = field(default_factory=dict)
    jsonld: list[dict] = field(default_factory=list)
    jsonld_raw: list[str] = field(default_factory=list)
    canonical: str | None = None
    og_type: str = ""
    site_name: str = ""

    def meta_first(self, *keys: str) -> str | None:
        for k in keys:
            v = self.meta.get(k.lower())
            if v and v[0].strip():
                return v[0].strip()
        return None

    def text_of(self, el) -> str:
        return clean_text(el.text_content()) if el is not None else ""


def _strip_comments(root):
    for el in root.iter(etree.Comment, etree.ProcessingInstruction, etree.Entity):
        el.getparent().remove(el)


def _parse_jsonld(raw: str) -> list[dict]:
    out: list[dict] = []
    s = raw.strip()
    for candidate in (s, _JSON_COMMENT.sub("", s), _TRAILING_COMMA.sub(r"\1", s),
                      _TRAILING_COMMA.sub(r"\1", _JSON_COMMENT.sub("", s))):
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
        except Exception:
            continue
        stack = [data]
        while stack:
            d = stack.pop()
            if isinstance(d, dict):
                if "@graph" in d and isinstance(d["@graph"], list):
                    stack.extend(d["@graph"])
                else:
                    out.append(d)
            elif isinstance(d, list):
                stack.extend(d)
        break
    return out


def parse_html(html: str | bytes, url: str | None = None, encoding: str | None = None) -> Page | None:
    """Parse HTML into a cleaned lxml tree plus head metadata. Returns None on empty input."""
    if html is None:
        return None
    if isinstance(html, bytes):
        if not html.strip():
            return None
        parser = lxml.html.HTMLParser(encoding=encoding) if encoding else lxml.html.HTMLParser()
        root = lxml.html.fromstring(html, parser=parser)
        if encoding is None and root is not None:
            # If the meta charset was Shift_JIS/EUC-JP etc. libxml2 already honoured it; otherwise force UTF-8
            # when the document declares it and the decode produced garbage.
            m = re.search(rb'charset\s*=\s*["\']?\s*([A-Za-z0-9_\-]+)', html[:4096], re.I)
            declared = m.group(1).decode("ascii", "ignore").lower() if m else ""
            if declared and declared not in ("utf-8", "utf8", "us-ascii", "ascii") and parser.encoding != declared:
                root = lxml.html.fromstring(html, parser=lxml.html.HTMLParser(encoding=declared))
    else:
        if not html.strip():
            return None
        root = lxml.html.fromstring(html, parser=lxml.html.HTMLParser())
    if root is None:
        return None
    if local(root.tag) in ("html", "document") or root.tag is etree.Element:
        doc_root = root
    else:
        doc_root = root.getroottree().getroot() if False else root  # fragment: treat the element itself as root
    if doc_root.tag is lxml.etree.Element:  # HTML() document wrapper
        doc_root = doc_root.getroot()
    _strip_comments(doc_root)
    page = Page(root=doc_root, body=None, url=url)
    # ---- head metadata (before we drop anything)
    for el in doc_root.iter("title"):
        if el.getparent() is None or local(el.getparent().tag) in ("head", "html", None):
            page.title_text = clean_text(el.text_content())
            break
    for el in doc_root.iter("meta"):
        k = el.get("property") or el.get("name") or el.get("itemprop") or el.get("http-equiv")
        if not k:
            continue
        v = el.get("content")
        if v is None:
            continue
        page.meta.setdefault(k.strip().lower(), []).append(v)
    for el in doc_root.iter("script"):
        if (el.get("type") or "").lower() in ("application/ld+json", "application/ld json"):
            raw = el.text or ""
            page.jsonld_raw.append(raw)
            page.jsonld.extend(_parse_jsonld(raw))
    for el in doc_root.iter("link"):
        if (el.get("rel") or "").lower() == "canonical":
            page.canonical = el.get("href")
    for el in doc_root.iter("html"):
        if el.get("lang"):
            page.lang_hints.append(el.get("lang"))
        if el.get("dir"):
            page.dir = el.get("dir").lower()
        break
    for k in ("og:locale", "content-language", "dc.language", "article:language"):
        v = page.meta_first(k)
        if v:
            page.lang_hints.append(v)
    for d in page.jsonld:
        if isinstance(d.get("inLanguage"), str):
            page.lang_hints.append(d["inLanguage"])
    page.og_type = (page.meta_first("og:type") or "").lower()
    page.site_name = page.meta_first("og:site_name") or page.meta_first("application-name") or page.meta_first("apple-mobile-web-app-title") or ""
    if page.dir is None and page.lang_hints and page.lang_hints[0].lower().split("-")[0] in ("fa", "ar", "he", "ur", "ps", "sd", "ckb", "ug"):
        page.dir = "rtl"
    # ---- cleanup: drop non-content elements
    for el in list(doc_root.iter()):
        t = local(el.tag)
        if t in _SKIP_TAGS or t is None:
            parent = el.getparent()
            if parent is not None:
                # keep the tail text (it belongs to the parent's flow)
                if el.tail:
                    prev = el.getprevious()
                    if prev is not None:
                        prev.tail = (prev.tail or "") + el.tail
                    else:
                        parent.text = (parent.text or "") + el.tail
                parent.remove(el)
    body = None
    for el in doc_root.iter("body"):
        body = el
        break
    page.body = body if body is not None else doc_root
    return page
