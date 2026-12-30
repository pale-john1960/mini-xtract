"""Persian (Jalali / Solar Hijri) and Islamic (Hijri) date formats with Arabic-Indic / Persian digits."""
from __future__ import annotations

import re

from ..text import normalize_digits
from .base import DateCandidate
from .common import find_time, hijri_to_gregorian, iso, iso_time, jalali_to_gregorian, plausible_year

JALALI_MONTHS = ["فروردین", "اردیبهشت", "خرداد", "تیر", "مرداد", "شهریور", "مهر", "آبان", "آذر", "دی", "بهمن", "اسفند"]
DARI_MONTHS = ["حمل", "ثور", "جوزا", "سرطان", "اسد", "سنبله", "میزان", "عقرب", "قوس", "جدی", "دلو", "حوت"]
_HIJRI = ["محرم", "صفر", "ربیع‌الاول", "ربیع‌الثانی", "جمادی‌الاول", "جمادی‌الثانی", "رجب", "شعبان", "رمضان", "شوال",
          "ذی‌القعده", "ذی‌الحجه"]
_HIJRI_ALT = {"ربیع الاول": 3, "ربیع الثانی": 4, "جمادی الاول": 5, "جمادی الثانی": 6, "ذی القعده": 11, "ذی الحجه": 12,
              "ذوالقعده": 11, "ذوالحجه": 12}
_HIJRI_NUM = {n: i + 1 for i, n in enumerate(_HIJRI)}
# Gregorian month names as written in Persian media (BBC-style transliterations)
_FA_GREG = ["ژانویه", "فوریه", "مارس", "آوریل", "مه", "ژوئن", "ژوئیه", "اوت", "سپتامبر", "اکتبر", "نوامبر", "دسامبر"]
_FA_GREG_NUM = {n: i + 1 for i, n in enumerate(_FA_GREG)}
_AR_LETTERS = str.maketrans({"ي": "ی", "ك": "ک", "ـ": ""})

_WEEKDAYS = r"(?:شنبه|یکشنبه|دوشنبه|سه‌شنبه|چهارشنبه|پنج‌شنبه|جمعه)"
_N = r"[۰-۹٠-٩0-9]+"
_S = r"[\s\u200c]*"
_NAMES = "|".join(sorted(set(JALALI_MONTHS + DARI_MONTHS + _HIJRI + list(_HIJRI_ALT) + _FA_GREG), key=len, reverse=True))
# ۱۰ دی ۱۴۰۴ | دی ۱۰، ۱۴۰۴
_DMY = re.compile(rf"(?<![\u0600-\u06ff\d])({_N}){_S}({_NAMES}){_S}[,،]?{_S}({_N})(?![\u0600-\u06ff\d])")
_MDY = re.compile(rf"({_NAMES}){_S}({_N}){_S}[,،]?{_S}({_N})(?![\u0600-\u06ff\d])")
_MY = re.compile(rf"({_NAMES}){_S}[,،]?{_S}({_N})(?![\u0600-\u06ff\d])")
_YMD_SEP = re.compile(r"(?<!\d)(\d{4})([-/.])(\d{1,2})\2(\d{1,2})(?!\d)")
_DMY_SEP = re.compile(r"(?<!\d)(\d{1,2})([-/.])(\d{1,2})\2(\d{4})(?!\d)")
_REL = re.compile(rf"({_N})?\s*(ثانیه|دقیقه|ساعت|روز|هفته|ماه|سال)\s*پیش|^\s*(دیروز|امروز|پریروز)")
_WEEKDAY_PREFIX = re.compile(rf"^\s*(?:{_WEEKDAYS}){_S}[,،]?{_S}")


def month_kind(name: str) -> tuple[int | None, str]:
    n = name.replace(" ", "\u200c")
    if n in JALALI_MONTHS:
        return JALALI_MONTHS.index(n) + 1, "jalali"
    if n in DARI_MONTHS:
        return DARI_MONTHS.index(n) + 1, "jalali"
    if n in _HIJRI_NUM:
        return _HIJRI_NUM[n], "hijri"
    if n in _FA_GREG_NUM:
        return _FA_GREG_NUM[n], "gregorian"
    if n in _HIJRI_ALT:
        return _HIJRI_ALT[n], "hijri"
    return None, "jalali"


def _from_cal(y: int, mo: int, d: int, cal: str, raw: str, rule: str, tm) -> DateCandidate | None:
    if cal == "jalali":
        if not (1200 <= y <= 1499):
            return None
        g = jalali_to_gregorian(y, mo, d)
        if not g or not plausible_year(g[0]):
            return None
        c = DateCandidate(iso(*g), calendar="jalali", score=0.95, raw=raw, rule=rule)
    elif cal == "hijri":
        if not (1300 <= y <= 1500):
            return None
        g = hijri_to_gregorian(y, mo, d)
        if not g or not plausible_year(g[0]):
            return None
        c = DateCandidate(iso(*g), calendar="hijri", approximate=True, score=0.75, raw=raw, rule=rule)
    else:  # Gregorian month names written in Persian
        g = (y, mo, d)
        if not plausible_year(y) or not iso(y, mo, d):
            return None
        c = DateCandidate(iso(y, mo, d), score=0.95, raw=raw, rule=rule)
    if tm:
        c.iso_time = iso_time(*tm)
    return c


def parse(text: str, default_year: int | None = None) -> list[DateCandidate]:
    t = normalize_digits(text).translate(_AR_LETTERS)
    t = _WEEKDAY_PREFIX.sub("", t)
    if not re.search(r"[\u0600-\u06ff]", t) and not re.search(r"1[2-4]\d\d[-/.]\d{1,2}[-/.]\d{1,2}", t):
        return []
    out: list[DateCandidate] = []
    tm = find_time(t)
    for m in _DMY.finditer(t):
        mo, cal = month_kind(m.group(2))
        if mo:
            c = _from_cal(int(m.group(3)), mo, int(m.group(1)), cal, m.group(0), "fa.dmy", tm)
            if c:
                out.append(c)
    for m in _MDY.finditer(t):
        mo, cal = month_kind(m.group(1))
        if mo:
            c = _from_cal(int(m.group(3)), mo, int(m.group(2)), cal, m.group(0), "fa.mdy", tm)
            if c:
                out.append(c)
    for m in _MY.finditer(t):
        mo, cal = month_kind(m.group(1))
        y = int(m.group(2))
        if not mo or cal != "jalali" or not (1200 <= y <= 1499):
            continue
        g = jalali_to_gregorian(y, mo, 1)
        if g and plausible_year(g[0]):
            out.append(DateCandidate(f"{g[0]:04d}-{g[1]:02d}", precision="month", calendar="jalali", score=0.45,
                                     raw=m.group(0), rule="fa.month_year"))
    # Numeric forms: the year range decides the calendar (1200–1499 Jalali, >=1800 Gregorian -> en.py).
    for m in _YMD_SEP.finditer(t):
        c = _from_cal(int(m.group(1)), int(m.group(3)), int(m.group(4)), "jalali", m.group(0), "fa.ymd_jalali", tm)
        if c:
            out.append(c)
    for m in _DMY_SEP.finditer(t):
        c = _from_cal(int(m.group(4)), int(m.group(3)), int(m.group(1)), "jalali", m.group(0), "fa.dmy_jalali", tm)
        if c:
            out.append(c)
    for m in _REL.finditer(t):
        out.append(DateCandidate(relative=True, score=0.1, raw=m.group(0).strip(), rule="fa.relative"))
    return out
