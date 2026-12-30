"""Render selected blocks as Markdown (headings, paragraphs, lists, quotes, code, images, simple tables)."""
from __future__ import annotations

import re

from .blocks import Block
from .html import local

_LIST_TAGS = {"li", "dd"}
_CODE_TAGS = {"pre", "code"}


def to_markdown(blocks: list[Block], title: str | None = None, base_url: str | None = None) -> str:
    out: list[str] = []
    if title:
        out.append(f"# {title.strip()}\n")
    prev_tag = None
    in_list = False
    for b in blocks:
        t = b.text.strip()
        tag = b.tag
        if not t:
            continue
        el_tag = local(b.elem.tag) if b.elem is not None else tag
        if el_tag in _CODE_TAGS or tag == "pre":
            if in_list:
                out.append("")
                in_list = False
            out.append("```\n" + t + "\n```\n")
            prev_tag = tag
            continue
        if b.heading_level:
            if in_list:
                out.append("")
                in_list = False
            level = min(6, b.heading_level + (1 if title else 0))
            out.append(f"{'#' * level} {t}\n")
            prev_tag = tag
            continue
        if el_tag == "blockquote":
            if in_list:
                out.append("")
                in_list = False
            out.append("\n".join("> " + line for line in t.split("\n")) + "\n")
            prev_tag = tag
            continue
        if el_tag in _LIST_TAGS or tag == "li":
            out.append(f"- {t}")
            in_list = True
            prev_tag = tag
            continue
        if el_tag in ("td", "th"):
            out.append(t + " ")
            prev_tag = tag
            continue
        if in_list:
            out.append("")
            in_list = False
        for im in b.images:
            src = im.get("src") or ""
            if src and not src.startswith("data:"):
                out.append(f"![{im.get('alt', '')}]({src})\n")
        out.append(t + "\n")
        prev_tag = tag
    md = "\n".join(out)
    md = re.sub(r"\n{3,}", "\n\n", md).strip() + "\n"
    return md
