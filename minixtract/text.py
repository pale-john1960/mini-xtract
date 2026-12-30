"""Text utilities shared by the extractor: normalisation, digit folding, word counting, scripts, metrics."""
from __future__ import annotations

import re
import unicodedata

import regex as _rx

# Zero-width / BOM characters that carry no content. ZWNJ (U+200C) is deliberately NOT here:
# Persian uses it inside words (می‌شود) and it must survive to the output.
_ZW = dict.fromkeys(map(ord, "\u200b\u200e\u200f\u2060\ufeff\u00ad"), None)
_NBSP = dict.fromkeys(map(ord, "\u00a0\u2007\u202f\u2002\u2003\u2004\u2005\u2008\u2029\u1680\u205f"), " ")

_WS = re.compile(r"[^\S\n]+")
_NL = re.compile(r"\n{3,}")
_TOKEN = _rx.compile(r"[\p{L}\p{N}]+")
_CJK = _rx.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff]")
_HAN = _rx.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_KANA = _rx.compile(r"[\u3040-\u30ff]")
_ARABIC = _rx.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff\ufb50-\ufdff\ufe70-\ufeff]")
_LATIN = _rx.compile(r"[A-Za-z\u00c0-\u024f\u1e00-\u1eff]")
_CYRILLIC = _rx.compile(r"[\u0400-\u04ff]")
_DIGITS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩" "۰۱۲۳۴۵۶۷۸۹" "０１２３４５６７８９",  # Arabic-Indic, Persian, full-width
    "0123456789" "0123456789" "0123456789",
)
# Persian-specific letters distinguish fa from ar: پ چ ژ گ plus the Persian yeh (ی U+06CC) and kaf (ک U+06A9).
_FA_ONLY = _rx.compile(r"[\u067e\u0686\u0698\u06af\u06cc\u06a9]")
# Characters that never get a space before them (Latin punctuation).
_NO_SPACE_BEFORE = ".,;:!?)]}»”’%‰"
_NO_SPACE_AFTER = "([{«“‘"


def normalize_digits(s: str) -> str:
    """Fold Arabic-Indic, Persian and full-width digits to ASCII."""
    return s.translate(_DIGITS)


def clean_text(s: str | None) -> str:
    """Remove zero-width characters, fold NBSP to space, collapse whitespace (newlines kept, max 2)."""
    if not s:
        return ""
    s = s.translate(_ZW).translate(_NBSP)
    s = _WS.sub(" ", s)
    s = _NL.sub("\n\n", s)
    return s.strip()


def key(s: str | None) -> str:
    """Comparison key: NFKC, lowercase, ASCII digits, letters/digits only separated by single spaces."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s).translate(_DIGITS).lower()
    return " ".join(_TOKEN.findall(s))


def join_pieces(a: str, b: str) -> str:
    """Join two text pieces with smart spacing (none between CJK chars or before closing punctuation)."""
    if not a:
        return b
    if not b:
        return a
    if b[0] in _NO_SPACE_BEFORE or a[-1] in _NO_SPACE_AFTER or _CJK.match(b[0]) or _CJK.match(a[-1]):
        return a + b
    return a + " " + b


def count_words(s: str) -> int:
    """Approximate word count that is sane for Latin/Arabic scripts (whitespace tokens) and CJK (chars/2)."""
    if not s:
        return 0
    cjk = len(_CJK.findall(s))
    n = sum(1 for t in s.split() if _TOKEN.search(t) and not _CJK.search(t))
    return n + (cjk + 1) // 2


def count_cjk(s: str) -> int:
    return len(_CJK.findall(s))


def script_counts(s: str):
    """Return (latin, arabic, han, kana, cyrillic) character counts."""
    return (
        len(_LATIN.findall(s)),
        len(_ARABIC.findall(s)),
        len(_HAN.findall(s)),
        len(_KANA.findall(s)),
        len(_CYRILLIC.findall(s)),
    )


def detect_language(text: str, hints: list[str] | None = None) -> str:
    """Detect page language from body text with hints (<html lang>, og:locale, content-language).

    Returns an ISO 639-1 code: en, fa, ar, ja, zh, ru, ... 'en' is the default for Latin text
    because we cannot cheaply separate European languages and our extractors treat them alike.
    """
    hints = [h.lower().replace("_", "-").split("-")[0] for h in (hints or []) if h]
    latin, arabic, han, kana, cyr = script_counts(text)
    if arabic and arabic >= max(latin, han, kana, cyr):
        return "fa" if (_FA_ONLY.search(text) or "fa" in hints) and "ar" not in hints[:1] else "ar"
    if kana:
        return "ja"
    if han and han >= max(latin, arabic):
        return "zh"
    if cyr and cyr > latin:
        return "ru"
    if hints and hints[0] in {"fa", "ar", "ja", "zh"}:
        # hinted non-Latin language but Latin-looking text: trust the hint only weakly
        return hints[0]
    return "en"


def tokens_for_metric(s: str, lang: str) -> list[str]:
    """Tokens used for body F1. en/fa: NFKC lowercase word tokens. ja/zh: overlapping character bigrams."""
    s = unicodedata.normalize("NFKC", s).translate(_DIGITS)
    if lang in ("ja", "zh"):
        chars = "".join(_TOKEN.findall(s))
        return [chars[i] + chars[i + 1] for i in range(len(chars) - 1)] or ([chars] if chars else [])
    return [t.lower() for t in _TOKEN.findall(s)]


def token_f1(a: list[str], b: list[str]) -> float:
    """Multiset-overlap F1 between two token lists (0.0 if both empty -> caller decides)."""
    if not a or not b:
        return 0.0
    from collections import Counter

    ca, cb = Counter(a), Counter(b)
    hits = sum((ca & cb).values())
    if hits == 0:
        return 0.0
    return 2.0 * hits / (len(a) + len(b))
