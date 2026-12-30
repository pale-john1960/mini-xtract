"""Calendar arithmetic and helpers shared by the locale parsers (no third-party dependencies)."""
from __future__ import annotations

import datetime as _dt
import math
import re

MIN_YEAR = 1990
MAX_YEAR = _dt.date.today().year + 1

MONTHS_EN = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
             "november", "december"]
MONTHS_EN_ABBR = [m[:3] for m in MONTHS_EN]

TIME_RE = re.compile(r"(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?::([0-5]\d))?(?:\s*(Z|[+-][01]?\d:?[0-5]\d|GMT|UTC))?", re.I)


def iso(y: int, m: int, d: int) -> str | None:
    try:
        return _dt.date(y, m, d).isoformat()
    except ValueError:
        return None


def plausible_year(y: int | None) -> bool:
    return y is not None and MIN_YEAR <= y <= MAX_YEAR


def iso_time(h: int, mi: int, s: int | None, tz: str | None = None) -> str:
    t = f"{h:02d}:{mi:02d}" + (f":{s:02d}" if s is not None else "")
    if tz:
        tz = tz.upper().replace("GMT", "+00:00").replace("UTC", "+00:00")
        if tz[0] in "+-" and ":" not in tz:
            tz = tz[:3] + ":" + tz[3:]
        t += tz
    return t


def find_time(text: str) -> tuple[int, int, int | None, str | None] | None:
    m = TIME_RE.search(text)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3)) if m.group(3) else None, m.group(4)


# ---------------------------------------------------------------- Gregorian <-> Julian day number
def _tdiv(a: int, b: int) -> int:
    """Truncating integer division (toward zero) — the jalaali formulas were written for JS `~~(a/b)`."""
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def g2d(gy: int, gm: int, gd: int) -> int:
    d = _tdiv((gy + _tdiv(gm - 8, 6) + 100100) * 1461, 4) + _tdiv(153 * ((gm + 9) % 12) + 2, 5) + gd - 34840408
    return d - _tdiv(_tdiv(gy + 100100 + _tdiv(gm - 8, 6), 100) * 3, 4) + 752


def d2g(jdn: int) -> tuple[int, int, int]:
    j = 4 * jdn + 139361631
    j = j + _tdiv(_tdiv(4 * jdn + 183187720, 146097) * 3, 4) * 4 - 3908
    i = _tdiv(j % 1461, 4) * 5 + 308
    gd = _tdiv(i % 153, 5) + 1
    gm = _tdiv(i, 153) % 12 + 1
    gy = _tdiv(j, 1461) - 100100 + _tdiv(8 - gm, 6)
    return gy, gm, gd


# ---------------------------------------------------------------- Jalali (Solar Hijri) — jalaali-js algorithm
_J_BREAKS = [-61, 9, 38, 199, 426, 686, 756, 818, 1111, 1181, 1210, 1635, 2060, 2097, 2192, 2262, 2324, 2394, 2456, 3178]


def _jal_cal(jy: int) -> tuple[int, int, int]:
    """Return (leap, gregorian year of Nowruz, March day of Nowruz) for a Jalali year."""
    if jy < _J_BREAKS[0] or jy >= _J_BREAKS[-1]:
        raise ValueError("unsupported Jalali year")
    gy = jy + 621
    leap_j, jp, jump = -14, _J_BREAKS[0], 0
    for jm in _J_BREAKS[1:]:
        jump = jm - jp
        if jy < jm:
            break
        leap_j += (jump // 33) * 8 + (jump % 33) // 4
        jp = jm
    n = jy - jp
    leap_j += (n // 33) * 8 + ((n % 33) + 3) // 4
    if jump % 33 == 4 and jump - n == 4:
        leap_j += 1
    leap_g = gy // 4 - ((gy // 100 + 1) * 3) // 4 - 150
    march = 20 + leap_j - leap_g
    if jump - n < 6:
        n = n - jump + (jump + 4) // 33 * 33
    leap = ((n + 1) % 33 - 1) % 4
    return leap, gy, march


def is_jalali_leap(jy: int) -> bool:
    return _jal_cal(jy)[0] == 0


def jalali_month_length(jy: int, jm: int) -> int:
    if jm <= 6:
        return 31
    if jm <= 11:
        return 30
    return 30 if is_jalali_leap(jy) else 29


def jalali_to_gregorian(jy: int, jm: int, jd: int) -> tuple[int, int, int] | None:
    try:
        if not (1 <= jm <= 12 and 1 <= jd <= jalali_month_length(jy, jm)):
            return None
        _, gy, march = _jal_cal(jy)
        return d2g(g2d(gy, 3, march) + (jm - 1) * 31 - (jm // 7) * (jm - 7) + jd - 1)
    except (ValueError, ZeroDivisionError):
        return None


def gregorian_to_jalali(gy: int, gm: int, gd: int) -> tuple[int, int, int]:
    jdn = g2d(gy, gm, gd)
    jy = d2g(jdn)[0] - 621
    leap, gyy, march = _jal_cal(jy)
    k = jdn - g2d(gyy, 3, march)
    if k >= 0:
        if k <= 185:
            return jy, 1 + k // 31, k % 31 + 1
        k -= 186
    else:
        jy -= 1
        k += 180 if leap == 1 else 179
    return jy, 7 + k // 30, k % 30 + 1


# ---------------------------------------------------------------- Hijri (tabular Islamic, Kuwaiti / civil epoch)
def is_hijri_leap(hy: int) -> bool:
    return (11 * hy + 14) % 30 < 11


def hijri_month_length(hy: int, hm: int) -> int:
    if hm % 2 == 1:
        return 30
    return 29 if hm != 12 else (30 if is_hijri_leap(hy) else 29)


def hijri_to_gregorian(hy: int, hm: int, hd: int) -> tuple[int, int, int] | None:
    """Tabular Islamic calendar; may differ from moon-sighting calendars by ±1 day (flagged `approximate`)."""
    if not (1 <= hm <= 12 and 1 <= hd <= hijri_month_length(hy, hm)):
        return None
    jdn = hd + math.ceil(29.5 * (hm - 1)) + (hy - 1) * 354 + (3 + 11 * hy) // 30 + 1948439
    return d2g(jdn)
