import datetime as dt
import pytest

from minixtract.dates import parse_dates
from minixtract.dates.common import (gregorian_to_jalali, hijri_to_gregorian, is_hijri_leap, is_jalali_leap,
                                     jalali_to_gregorian)
from minixtract.dates.ja import kanji_to_int


@pytest.mark.parametrize("y,m,d,exp", [(1404, 10, 10, (2025, 12, 31)), (1403, 1, 1, (2024, 3, 20)),
                                       (1404, 1, 1, (2025, 3, 21)), (1405, 9, 9, (2026, 11, 30)),
                                       (1403, 12, 30, (2025, 3, 20))])
def test_jalali_known_dates(y, m, d, exp):
    assert jalali_to_gregorian(y, m, d) == exp


def test_jalali_leap():
    assert is_jalali_leap(1403)
    assert not is_jalali_leap(1404)
    assert jalali_to_gregorian(1404, 12, 30) is None  # 1404 is not a leap year


def test_jalali_round_trip():
    d = dt.date(1995, 1, 1)
    end = dt.date(2035, 12, 31)
    while d <= end:
        jy, jm, jd = gregorian_to_jalali(d.year, d.month, d.day)
        assert jalali_to_gregorian(jy, jm, jd) == (d.year, d.month, d.day), d
        d += dt.timedelta(days=1)


def test_hijri_tabular():
    # 1 Muharram 1447 = 26 June 2025 in the Umm al-Qura calendar; tabular agrees.
    assert hijri_to_gregorian(1447, 1, 1) in ((2025, 6, 26), (2025, 6, 27))
    assert hijri_to_gregorian(1447, 12, 10) == (2026, 5, 27) or hijri_to_gregorian(1447, 12, 10) == (2026, 5, 26)
    assert is_hijri_leap(1447)


@pytest.mark.parametrize("text,expected,rule_prefix", [
    ("March 2, 2004", "2004-03-02", "en.mdy"),
    ("2 March 2004", "2004-03-02", "en.dmy"),
    ("Mar. 2 2004", "2004-03-02", "en.mdy"),
    ("Published May 4, 2026", "2026-05-04", "en.mdy"),
    ("Sunday, March 2, 2004", "2004-03-02", "en.mdy"),
    ("2004-03-02T10:00:00+00:00", "2004-03-02", "en.iso"),
    ("2004-03-02 10:00", "2004-03-02", "en.iso"),
    ("2004/03/02", "2004-03-02", "en.ymd"),
    ("2004.03.02", "2004-03-02", "en.ymd"),
    ("14/03/2004", "2004-03-14", "en.dmy"),
    ("03/14/2004", "2004-03-14", "en.mdy"),
    ("le 02/03/2004", "2004-03-02", "en.dmy"),
    ("1700000000", "2023-11-14", "en.epoch_s"),
    ("March 2004", "2004-03", "en.month_year"),
    # Persian
    ("۱۰ دی ۱۴۰۴", "2025-12-31", "fa.dmy"),
    ("۱۴۰۴/۱۰/۱۰", "2025-12-31", "fa.ymd_jalali"),
    ("1404/10/10", "2025-12-31", "fa.ymd_jalali"),
    ("۱۴۰۴-۱۰-۱۰ ساعت ۱۲:۳۰", "2025-12-31", "fa.ymd_jalali"),
    ("سه‌شنبه ۱۰ دی ۱۴۰۴", "2025-12-31", "fa.dmy"),
    ("دی ۱۰، ۱۴۰۴", "2025-12-31", "fa.mdy"),
    ("۲۵ دسامبر ۲۰۲۵", "2025-12-25", "fa.dmy"),
    ("۱۰ ذی‌الحجه ۱۴۴۷", "2026-05-27", "fa.dmy"),
    ("بهمن ۱۴۰۴", "2026-01", "fa.month_year"),
    ("۲۰۲۵/۱۲/۳۱", "2025-12-31", "en.ymd"),
    # Japanese
    ("2026年5月4日", "2026-05-04", "ja.ymd"),
    ("令和8年5月4日", "2026-05-04", "ja.ymd"),
    ("令和元年5月1日", "2019-05-01", "ja.ymd"),
    ("平成20年3月2日", "2008-03-02", "ja.ymd"),
    ("昭和64年1月7日", None, None),  # before MIN_YEAR -> dropped
    ("二〇二六年五月四日", "2026-05-04", "ja.ymd"),
    ("2026年5月4日（月）午後3時30分", "2026-05-04", "ja.ymd"),
    ("2026/05/04", "2026-05-04", "en.ymd"),
    ("2026.5.4", "2026-05-04", "en.ymd"),
])
def test_parse_dates(text, expected, rule_prefix):
    out = parse_dates(text, lang=None, default_year=2026)
    if expected is None:
        assert not [c for c in out if c.iso_date], out
        return
    ok = [c for c in out if c.iso_date and c.iso_date.startswith(expected)]
    assert ok, (text, [(c.iso_date, c.rule, c.raw) for c in out])
    if rule_prefix:
        assert any(c.rule.startswith(rule_prefix) for c in ok), [(c.iso_date, c.rule) for c in ok]


def test_month_day_japanese_uses_default_year():
    out = parse_dates("5月4日", default_year=2026)
    assert any(c.iso_date == "2026-05-04" for c in out)


def test_relative_dates_are_flagged_not_absolute():
    for text in ("۲ ساعت پیش", "3時間前", "دیروز", "昨日"):
        out = parse_dates(text)
        assert any(c.relative and not c.iso_date for c in out), text


def test_time_extraction():
    out = parse_dates("2026年5月4日 午後3時30分")
    c = [c for c in out if c.rule == "ja.ymd"][0]
    assert c.iso_time.startswith("15:30")
    out = parse_dates("March 2, 2004 10:30 GMT")
    assert any(c.iso_time and c.iso_time.startswith("10:30") for c in out)


def test_kanji_numerals():
    assert kanji_to_int("二〇二六") == 2026
    assert kanji_to_int("二十三") == 23
    assert kanji_to_int("十") == 10
    assert kanji_to_int("8") == 8
    assert kanji_to_int("あ") is None
