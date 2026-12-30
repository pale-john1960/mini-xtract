"""Japanese date formats: Gregorian and era (令和/平成/昭和/大正/明治) years, kanji numerals, 時/分."""
from __future__ import annotations

import re

from ..text import normalize_digits
from .common import find_time, iso, iso_time, plausible_year
from .base import DateCandidate

# era name -> (start year offset: Gregorian = offset + era year)
ERAS = {"令和": 2018, "平成": 1988, "昭和": 1925, "大正": 1911, "明治": 1867, "西暦": 0}
_KANJI = {"〇": 0, "零": 0, "元": 1, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_K_OKU = r"[〇零元一二三四五六七八九十百千万]*"
_ERA = "|".join(ERAS)
_WEEKDAY = r"(?:\(|（)?(?:月|火|水|木|金|土|日)曜?(?:\)|）)?"

# 2026年5月4日 | 令和8年5月4日 | 二〇二六年五月四日 ; optional (月) weekday ; optional time 9時30分 or 09:30
_K_NUM = rf"(\d{{1,4}}|[〇零元一二三四五六七八九十百千万]+)"
_YMD = re.compile(
    rf"(?<![\d年])\s*({_ERA})?\s*{_K_NUM}\s*年\s*{_K_NUM}\s*月\s*{_K_NUM}\s*日"
    rf"\s*(?:{_WEEKDAY})?(?:\s*(午前|午後)?\s*(\d{{1,2}})\s*時(?:\s*(\d{{1,2}})\s*分)?(?:\s*(\d{{1,2}})\s*秒)?)?"
)
_MD = re.compile(rf"(?<![\d年月])\s*({_ERA})?\s*{_K_NUM}\s*月\s*{_K_NUM}\s*日")
_YM = re.compile(rf"(?<![\d年])\s*({_ERA})?\s*{_K_NUM}\s*年\s*{_K_NUM}\s*月(?!\s*[〇零元一二三四五六七八九十\d])")
_SEP = re.compile(r"(?<!\d)(\d{4})[/.-](\d{1,2})[/.-](\d{1,2})(?!\d)")
_REL = re.compile(r"(\d+)\s*(秒|分|時間|日|週間|ヶ月|年)前|^(昨日|本日|今日|明日|明後日|一昨日)")
_CLOCK = re.compile(r"(午前|午後)\s*(\d{1,2})\s*時(?:\s*(\d{1,2})\s*分)?(?:\s*(\d{1,2})\s*秒)?")
_JP_TIME = re.compile(r"(?<!\d)(\d{1,2})\s*時\s*(\d{1,2})\s*分")


def kanji_to_int(s: str) -> int | None:
    """Convert 二〇二六 (positional), 二十三 / 十 / 百 (powers of ten) or ASCII digits to int; None if not a numeral."""
    if not s:
        return None
    if s.isdigit():
        return int(s)
    if s == "元":
        return 1
    if any(ch not in _KANJI and ch not in "十百千" for ch in s):
        return None
    if all(ch in _KANJI for ch in s):  # positional digits: 二〇二六 -> 2026
        return int("".join(str(_KANJI[ch]) for ch in s))
    total, section, number = 0, 0, 0
    for ch in s:
        if ch in _KANJI:
            number = _KANJI[ch]
        elif ch == "十":
            section += (number or 1) * 10
            number = 0
        elif ch == "百":
            section += (number or 1) * 100
            number = 0
        elif ch == "千":
            section += (number or 1) * 1000
            number = 0
    return total + section + number


def _year(era: str | None, y: str) -> int | None:
    yi = kanji_to_int(y)
    if yi is None:
        return None
    if era:
        if era == "西暦":
            return yi
        if yi == 1 and era != "西暦":
            return ERAS[era] + 1
        return ERAS[era] + yi
    return yi if yi >= 1000 else None


def parse(text: str, default_year: int | None = None) -> list[DateCandidate]:
    t = normalize_digits(text)
    if not re.search(r"[年月日前]", t):
        return []
    out: list[DateCandidate] = []
    for m in _YMD.finditer(t):
        era, y, mo, d = m.group(1), m.group(2), m.group(3), m.group(4)
        yi = _year(era, y)
        mi, di = kanji_to_int(mo), kanji_to_int(d)
        if yi is None or mi is None or di is None or not plausible_year(yi):
            continue
        s = iso(yi, mi, di)
        if not s:
            continue
        c = DateCandidate(iso_date=s, score=1.0 if not era else 0.98, raw=m.group(0).strip(), rule="ja.ymd")
        if m.group(5) and m.group(6):
            h = int(m.group(6)) % 12
            if m.group(5) == "午後":
                h += 12
            c.iso_time = iso_time(h, int(m.group(7) or 0), int(m.group(8)) if m.group(8) else None)
        out.append(c)
    if not out:
        for m in _YM.finditer(t):
            yi = _year(m.group(1), m.group(2))
            mi = kanji_to_int(m.group(3))
            if yi and mi and plausible_year(yi) and 1 <= mi <= 12:
                out.append(DateCandidate(iso_date=f"{yi:04d}-{mi:02d}", precision="month", score=0.5,
                                         raw=m.group(0).strip(), rule="ja.ym"))
    for m in ([] if any(True for _ in _YMD.finditer(t)) else _MD.finditer(t)):
        # month-day only makes sense when the text has no full year-month-day (even an implausible one)
        mi, di = kanji_to_int(m.group(2)), kanji_to_int(m.group(3))
        if mi is None or di is None or not (1 <= mi <= 12 and 1 <= di <= 31):
            continue
        y = default_year
        if y and plausible_year(y):
            s = iso(y, mi, di)
            if s:
                out.append(DateCandidate(iso_date=s, score=0.55, raw=m.group(0).strip(), rule="ja.md"))
    for m in _SEP.finditer(t):
        yi, mi, di = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if plausible_year(yi):
            s = iso(yi, mi, di)
            if s:
                out.append(DateCandidate(iso_date=s, score=0.85, raw=m.group(0), rule="ja.sep"))
    for m in _REL.finditer(t):
        out.append(DateCandidate(relative=True, score=0.1, raw=m.group(0), rule="ja.relative"))
    return out
