"""Multilingual date parsing.

Each locale module exposes `parse(text) -> list[DateCandidate]`; the common module merges results.
A DateCandidate carries an ISO date/time, the precision we actually resolved (day/month/year),
the calendar it came from and a confidence score used by the date ranker as a feature.
"""
from __future__ import annotations

from .base import DateCandidate  # noqa: F401  (public type)


def parse_dates(text: str, lang: str | None = None, default_year: int | None = None) -> list[DateCandidate]:
    """Run all locale parsers; `lang` only re-orders priorities (parsers are safe to run on any text)."""
    text = (text or "").strip()
    if not text or len(text) > 200:
        return []
    from . import en, fa, ja

    out: list[DateCandidate] = []
    out += en.parse(text, default_year=default_year)
    out += fa.parse(text, default_year=default_year)
    out += ja.parse(text, default_year=default_year)
    if lang == "fa":
        for c in out:
            if c.calendar == "jalali":
                c.score = min(1.0, c.score + 0.2)
    if lang == "ja":
        for c in out:
            if c.rule.startswith("ja."):
                c.score = min(1.0, c.score + 0.2)
    # de-duplicate by iso_date+precision keeping the best score
    best: dict[tuple, DateCandidate] = {}
    for c in out:
        k = (c.iso_date, c.precision, c.relative)
        if k not in best or c.score > best[k].score:
            best[k] = c
    return sorted(best.values(), key=lambda c: -c.score)
