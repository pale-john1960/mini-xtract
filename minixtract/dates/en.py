"""English / international date formats."""
from __future__ import annotations

import datetime as _dt
import re

from .base import DateCandidate
from .common import MONTHS_EN, MONTHS_EN_ABBR, find_time, iso, iso_time, plausible_year

_M = "|".join(MONTHS_EN + MONTHS_EN_ABBR)
_MONTH_NUM = {m: i + 1 for i, m in enumerate(MONTHS_EN)}
_MONTH_NUM.update({m: i + 1 for i, m in enumerate(MONTHS_EN_ABBR)})

_DMY = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_M})\.?,?\s+(\d{{4}})\b", re.I)   # 2 March 2004
_MDY = re.compile(rf"\b({_M})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I)   # March 2, 2004
_MY = re.compile(rf"\b({_M})\.?,?\s+(\d{{4}})\b", re.I)                                 # March 2004
_ISO_DT = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.\d+)?)?\s*(Z|[+-]\d{2}:?\d{2})?)?")
_NUM_YMD = re.compile(r"(?<!\d)(\d{4})([-/.])(\d{1,2})\2(\d{1,2})(?!\d)")               # 2004/03/02
_NUM_DMY = re.compile(r"(?<!\d)(\d{1,2})([-/.])(\d{1,2})\2(\d{4})(?!\d)")               # 02/03/2004 (ambiguous)
_COMPACT = re.compile(r"(?<!\d)(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(?::(\d{2}))?(?!\d)")
_EPOCH_S = re.compile(r"^\s*(1[0-9]{9})\s*$")
_EPOCH_MS = re.compile(r"^\s*(1[0-9]{12})\s*$")
_YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
_EU_HINT = re.compile(r"\b(le|du|publi[ée]e?|par|vom|am|den|il|el|op|de)\b", re.I)


def _mk(y, m, d, rule, raw, score, t=None, precision="day") -> DateCandidate | None:
    if not plausible_year(y):
        return None
    if precision == "day":
        s = iso(y, m, d)
        if not s:
            return None
    else:
        s = f"{y:04d}" + (f"-{m:02d}" if precision == "month" else "")
    c = DateCandidate(iso_date=s, precision=precision, score=score, raw=raw, rule=rule)
    if t:
        c.iso_time = iso_time(*t)
    return c


def parse(text: str, default_year: int | None = None) -> list[DateCandidate]:
    out: list[DateCandidate] = []
    t = find_time(text)
    m = _ISO_DT.search(text)
    if m:
        c = _mk(int(m.group(1)), int(m.group(2)), int(m.group(3)), "en.iso", m.group(0), 1.0)
        if c:
            if m.group(4):
                tz = m.group(7)
                if tz and tz != "Z" and ":" not in tz:
                    tz = tz[:3] + ":" + tz[3:]
                c.iso_time = iso_time(int(m.group(4)), int(m.group(5)), int(m.group(6)) if m.group(6) else None, tz)
            out.append(c)
            return out
    m = _COMPACT.search(text)
    if m:
        c = _mk(int(m.group(1)), int(m.group(2)), int(m.group(3)), "en.compact", m.group(0), 0.9,
                (int(m.group(4)), int(m.group(5)), int(m.group(6)) if m.group(6) else None, None))
        if c:
            out.append(c)
    for m in _DMY.finditer(text):
        c = _mk(int(m.group(3)), _MONTH_NUM[m.group(2).lower()[:3]], int(m.group(1)), "en.dmy", m.group(0), 0.95, t)
        if c:
            out.append(c)
    for m in _MDY.finditer(text):
        c = _mk(int(m.group(3)), _MONTH_NUM[m.group(1).lower()[:3]], int(m.group(2)), "en.mdy", m.group(0), 0.95, t)
        if c:
            out.append(c)
    for m in _MY.finditer(text):
        c = _mk(int(m.group(2)), _MONTH_NUM[m.group(1).lower()[:3]], 1, "en.month_year", m.group(0), 0.5, precision="month")
        if c:
            out.append(c)
    for m in _NUM_YMD.finditer(text):
        y = int(m.group(1))
        if y < 1800:
            continue  # Jalali / Hijri years are handled by fa.py
        c = _mk(y, int(m.group(3)), int(m.group(4)), "en.ymd", m.group(0), 0.9, t)
        if c:
            out.append(c)
    for m in _NUM_DMY.finditer(text):
        a, b, y = int(m.group(1)), int(m.group(3)), int(m.group(4))
        mdy = a <= 12 and b <= 31
        dmy = b <= 12 and a <= 31
        if mdy and dmy:
            kind, mo, d = ("dmy", b, a) if _EU_HINT.search(text) else ("mdy", a, b)
            score = 0.6
        elif mdy:
            kind, mo, d, score = "mdy", a, b, 0.85
        elif dmy:
            kind, mo, d, score = "dmy", b, a, 0.85
        else:
            continue
        c = _mk(y, mo, d, f"en.{kind}", m.group(0), score, t)
        if c:
            out.append(c)
    m = _EPOCH_S.match(text)
    if m:
        dt = _dt.datetime.fromtimestamp(int(m.group(1)), _dt.timezone.utc)
        out.append(DateCandidate(dt.date().isoformat(), dt.strftime("%H:%M:%S+00:00"), score=0.9, raw=m.group(1), rule="en.epoch_s"))
    m = _EPOCH_MS.match(text)
    if m:
        dt = _dt.datetime.fromtimestamp(int(m.group(1)) / 1000, _dt.timezone.utc)
        out.append(DateCandidate(dt.date().isoformat(), dt.strftime("%H:%M:%S+00:00"), score=0.9, raw=m.group(1), rule="en.epoch_ms"))
    if not out:
        for m in _YEAR.finditer(text):
            if plausible_year(int(m.group(1))):
                out.append(DateCandidate(m.group(1), precision="year", score=0.2, raw=m.group(0), rule="en.year"))
    return out
