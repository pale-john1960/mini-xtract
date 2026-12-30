import json

import pytest

from minixtract.extract import analyze, extract
from minixtract.text import count_words, detect_language, token_f1, tokens_for_metric


@pytest.mark.parametrize("lang,title,author,date,phrase", [
    ("en", "Why we batched our writes", "Tae Kim", "2026-05-04", "ten milliseconds"),
    ("fa", "چرا نوشتن‌ها را دسته‌ای کردیم", "سارا محمدی", "2025-12-31", "ده میلی‌ثانیه"),
    ("ja", "書き込みをバッチ化した理由", "田中一郎", "2026-05-04", "10ミリ秒"),
])
def test_extract_fixtures(lang, title, author, date, phrase):
    html = open(f"examples/{lang}.html", encoding="utf-8").read()
    r = extract(html, url="https://example.org/blog/batched-writes", model=False)  # heuristic path
    assert r["title"] == title
    assert author in r["authors"]
    assert r["publishedAt"] == date
    assert r["isArticle"] is True
    assert phrase in r["bodyText"]
    assert r["language"] == lang
    assert "Related posts" not in r["bodyText"] and "مطالب مرتبط" not in r["bodyText"] and "関連記事" not in r["bodyText"]
    assert r["debug"]["selected"] >= 4
    json.dumps(r, ensure_ascii=False)  # serialisable


def test_br_paragraphs_are_split_for_cjk_blogs():
    html = '<html lang="ja"><body><div class="entry-body">一つ目の段落です。<br><br>二つ目の段落です。テストです。<br>三つ目の行です。<br><br>四つ目の段落です。</div></body></html>'
    an = analyze(html)
    texts = [b.text for b in an.blocks]
    assert len(texts) == 3
    assert texts[0] == "一つ目の段落です。"
    assert "\n" in texts[1]


def test_zwnj_is_preserved():
    html = '<html lang="fa" dir="rtl"><body><p>این یک متنِ می‌باشد که نیم‌فاصله دارد.</p></body></html>'
    an = analyze(html)
    assert "می‌باشد" in an.blocks[0].text and "نیم‌فاصله" in an.blocks[0].text


def test_word_count_and_language():
    assert count_words("hello world foo") == 3
    assert count_words("今日は良い天気です") >= 4
    assert detect_language("این یک متن فارسی است") == "fa"
    assert detect_language("これは日本語のテキストです") == "ja"
    assert detect_language("This is English text") == "en"
    assert detect_language("هذا نص عربي") == "ar"


def test_token_f1():
    a = tokens_for_metric("The quick brown fox jumps", "en")
    b = tokens_for_metric("the quick brown fox", "en")
    assert 0.0 < token_f1(a, b) < 1.0
    assert token_f1([], []) == 0.0


@pytest.mark.parametrize("lang,phrase", [("en", "ten milliseconds"), ("fa", "ده میلی‌ثانیه"), ("ja", "10ミリ秒")])
def test_smoke_model_runs(lang, phrase):
    """The smoke model (tiny corpus) must load and run; quality claims need the full NewsXLM training."""
    html = open(f"examples/{lang}.html", encoding="utf-8").read()
    r = extract(html, url="https://example.org/blog/batched-writes", model="minixtract/models/smoke.json.gz")
    assert r["debug"]["method"].startswith(("model", "heuristic"))
    assert r["title"]
