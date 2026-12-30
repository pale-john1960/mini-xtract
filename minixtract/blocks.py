"""Segment the DOM into text blocks (paragraph-like units) with layout context.

A *block* is a paragraph-like run of visible text together with its owning element. Block children
(`<p>`, `<li>`, `<td>` …) own their inline content; containers (`<div>` etc.) own inline runs directly
inside them. A `<br><br>` inside a run starts a new block — Japanese blogs commonly separate paragraphs
that way instead of using `<p>`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .html import (_BLOCK_TAGS, _HEADING_TAGS, _INLINE_TAGS, _SECTIONING, _SKIP_TAGS, _UI_TAGS, class_string,
                   is_hidden, local)
from .text import clean_text, count_words, join_pieces


@dataclass
class Block:
    idx: int
    elem: object
    tag: str
    text: str = ""
    words: int = 0
    link_words: int = 0
    links: int = 0
    images: list = field(default_factory=list)
    heading_level: int = 0
    hidden: bool = False
    depth: int = 0
    flags: dict = field(default_factory=dict)
    itemprop: str = ""
    cls: str = ""
    ancestors_cls: list = field(default_factory=list)
    br_count: int = 0
    newlines: int = 0
    datetime: str | None = None
    ancestors: list = field(default_factory=list)
    parent: object = None
    key: str = ""

    @property
    def link_density(self) -> float:
        return self.link_words / self.words if self.words else 0.0


def _collect(el, in_link, pieces, images, link_ids):
    """Flatten an inline subtree into pieces: ('t', text, in_link) and ('br',)."""
    tag = local(el.tag)
    if tag in _SKIP_TAGS or tag is None:
        return
    if tag == "br":
        pieces.append(("br",))
        return
    if tag == "img":
        images.append({"src": el.get("data-src") or el.get("data-original") or el.get("src") or "",
                       "alt": el.get("alt") or ""})
        return
    if tag == "a":
        link_ids.add(id(el))
        in_link = True
    if el.text:
        pieces.append(("t", el.text, in_link))
    for ch in el:
        _collect(ch, in_link, pieces, images, link_ids)
        if ch.tail:
            pieces.append(("t", ch.tail, in_link))


def _context(el):
    flags = {v: False for v in set(_SECTIONING.values())}
    flags["in_ui"] = local(el.tag) in _UI_TAGS
    ancestors = []
    p = el.getparent()
    while p is not None:
        ancestors.append(p)
        t = local(p.tag)
        if t in _SECTIONING:
            flags[_SECTIONING[t]] = True
        p = p.getparent()
    return {"flags": flags, "depth": len(ancestors), "ancestors": ancestors}


def _flush(container, tag, items, blocks: list):
    """Turn the inline `items` of `container` into one or more blocks."""
    pieces, images, link_ids = [], [], set()
    for it in items:
        if it[0] == "text":
            pieces.append(("t", it[1], False))
        elif it[0] == "br":
            pieces.append(("br",))
        else:
            _collect(it[1], False, pieces, images, link_ids)
    segs: list[list] = [[]]
    br_run = 0
    for p in pieces:
        if p[0] == "br":
            br_run += 1
            if br_run == 2:
                if segs[-1]:
                    segs.append([])
                br_run = 0
            continue
        if not p[1].strip():
            continue
        if br_run == 1:
            segs[-1].append(("t", "\n", False))
        br_run = 0
        segs[-1].append(p)
    total_br = sum(1 for p in pieces if p[0] == "br")
    split = len(segs) > 1
    info = None
    for seg in segs:
        text, link_text = "", ""
        for kind, s, lk in seg:
            c = "\n" if s == "\n" else clean_text(s)
            if not c:
                continue
            if lk:
                link_text = link_text + c if (c == "\n" or link_text.endswith("\n")) else join_pieces(link_text, c)
            text = text + c if (c == "\n" or text.endswith("\n")) else join_pieces(text, c)
        text = clean_text(text)
        if not text:
            continue
        if info is None:
            info = _context(container)
        b = Block(idx=len(blocks), elem=container, tag="#br" if split else tag, text=text, words=count_words(text))
        b.link_words = min(count_words(link_text), b.words) if link_text else 0
        b.links = len(link_ids) if not split else max(1, len(link_ids) // len(segs))
        b.images = images
        b.br_count = total_br
        b.newlines = text.count("\n")
        b.flags = info["flags"]
        b.depth = info["depth"]
        b.hidden = is_hidden(container)
        b.itemprop = container.get("itemprop") or ""
        b.cls = class_string(container)
        b.ancestors_cls = [class_string(a) for a in info["ancestors"][:6]]
        b.ancestors = info["ancestors"]
        b.parent = container.getparent()
        b.heading_level = 0 if split else _HEADING_TAGS.get(local(container.tag), 0)
        if local(container.tag) == "time" or container.get("datetime"):
            b.datetime = container.get("datetime")
        blocks.append(b)


def extract_blocks(body) -> list[Block]:
    """Walk the cleaned tree and emit blocks in document order."""
    blocks: list[Block] = []

    def walk(el):
        items: list = []
        if el.text and el.text.strip():
            items.append(("text", el.text))
        for ch in el:
            t = local(ch.tag)
            if t in _SKIP_TAGS or t is None:
                pass
            elif t == "br":
                items.append(("br",))
            elif t in _INLINE_TAGS or t in _UI_TAGS:
                if t in _INLINE_TAGS and any(local(d.tag) in _BLOCK_TAGS for d in ch.iterdescendants()):
                    _flush(el, "#inline", items, blocks)
                    items = []
                    walk(ch)
                else:
                    items.append(("inline", ch))
            else:
                _flush(el, "#inline", items, blocks)
                items = []
                walk(ch)
            if ch.tail and ch.tail.strip():
                items.append(("text", ch.tail))
        _flush(el, local(el.tag) or "div", items, blocks)

    walk(body)
    return blocks
