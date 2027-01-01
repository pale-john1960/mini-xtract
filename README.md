# mini-xtract

**New here? Read [How mini-xtract works](docs/HOW_IT_WORKS.md)** — a plain-language guide (Part 1, no technical background needed) and a technical reference (Part 2).

Local, CPU-only article extraction from raw HTML for **English, Persian (fa) and Japanese (ja)**:
title, authors, publication date and body text, predicted by small gradient-boosted-tree models over
text-block features. No browser, no network calls at inference, NumPy-only model runtime.

```python
from minixtract import extract

article = extract(html, url="https://example.org/blog/batched-writes")   # uses models/model.json.gz once trained
print(article["title"], article["authors"], article["publishedAt"])
print(article["isArticle"], article["bodyConfidence"], article["wordCount"])
print(article["bodyText"][:200])
```

Output keys (reference-compatible superset): `isArticle`, `isArticleConfidence`, `title`, `authors`,
`publishedAt` (ISO date, Jalali/Hijri converted to Gregorian), `publishedAtRaw`, `datePrecision`,
`dateApproximate`, `bodyText`, `bodyConfidence`, `language`, `dir`, `wordCount`, `description`, `siteName`.

## Quick start (install → run → download → train → use)
```bash
pip install -e ".[ml,data,baselines]"     # 1. install (Python 3.10+)
python -m minixtract.web                  # 2. run — opens the web UI at http://127.0.0.1:8765
```
In the page: **Download data** (≈ 1,200 gold-labelled pages, < 1 GB, cached — reruns never download a verified
page again; each click reads up to 600 MB in one step, click again to continue; the console shows every request
and where each file is written) → **Train model** (a few minutes; live
log) → extract. If Hugging Face rate-limits the download (`429` in the console), paste a free access token
(<https://huggingface.co/settings/tokens>, read access) into the token field of the Data card — the download
resumes where it stopped. Every training run saves `minixtract/models/model.json.gz` (the latest model) plus a
timestamped copy (`model-YYYYMMDD-HHMMSS.json.gz`); pick any of them in the **Model** menu of the extractor,
press **Test** next to a model to score it on the downloaded pages (body F1, title/author/date accuracy), or
**Download** to save the model file. The download step also imports three public gold benchmark sets (Scrapinghub,
WCXB, WebMainBench) as extra training data; their archives are kept in `data/downloads/`.
Headless equivalents:
```bash
python -m minixtract.web --train          # download + train, then serve
python -m training.run_pipeline           # download + train + evaluate (no server)
```

## Use
```python
from minixtract import extract

article = extract(html, url="https://example.org/blog/batched-writes")   # uses the trained model once you have one
print(article["title"], article["authors"], article["publishedAt"], article["isArticle"])
print(article["bodyText"][:300])
```
Command line: `python -m minixtract page.html --url https://example.org/post --pretty`.
Until a trained model exists, `extract()` uses the built-in heuristic; `minixtract/models/smoke.json.gz` is a
tiny demo model (`extract(html, model="minixtract/models/smoke.json.gz")`).

Output keys: `isArticle`, `isArticleConfidence`, `title`, `authors`, `publishedAt` (ISO date; Jalali/Hijri
converted to Gregorian), `publishedAtRaw`, `datePrecision`, `dateApproximate`, `bodyText`, `bodyConfidence`,
`markdown`, `language`, `dir`, `wordCount`, `images`, `description`, `siteName`, `blocks` (debug).

## Web UI
A single local page (no external assets, dark/light theme): URL fetch, paste HTML, drop files as a batch;
example pages in English, فارسی, 日本語; article view with automatic RTL/CJK fonts, author chips, date with
calendar-conversion badge and confidence meters; tabs Article · Markdown · JSON · **Blocks** (per-block
probability); a **Model & data** panel with cache status, Download / Verify / Train buttons and a live console.
The server binds to 127.0.0.1 only; pages you fetch by URL are retrieved by the local process (5 MB / 20 s caps,
private addresses blocked).

## Tests
```bash
python -m pytest -q
```

## Documentation
- [`dev/HANDOFF.md`](dev/HANDOFF.md) — start here (new session / contributor)
- [`dev/PLAN.md`](dev/PLAN.md) — goals, decisions, phase status
- [`dev/DEVLOG.md`](dev/DEVLOG.md) — session log
- [`dev/ARCHITECTURE.md`](dev/ARCHITECTURE.md) · [`dev/DATA.md`](dev/DATA.md) · [`dev/BENCHMARKS.md`](dev/BENCHMARKS.md) · [`dev/REFERENCE.md`](dev/REFERENCE.md)

## License
License: to be chosen by the repository owner (the reference library is MIT). Datasets used for training keep their own terms (see `dev/DATA.md`).
