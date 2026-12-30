# mini-xtract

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

## Install
```bash
pip install -e .                 # library: lxml, numpy, regex
pip install -e ".[ml,data,baselines,dev]"   # + LightGBM/sklearn/pandas, HF/requests, trafilatura/readability, pytest
```

## Command line
```bash
python -m minixtract page.html --url https://example.org/post --pretty
python -m minixtract - --lang fa < page.html          # stdin
```

## Status
By default `extract()` uses a **density/link-density heuristic** (no model file installed). The repository
ships `minixtract/models/smoke.json.gz`, a model trained on ~100 RSS-crawled pages purely to prove the
pipeline end to end — pass `model="minixtract/models/smoke.json.gz"` to try it. Running the full training
below writes `minixtract/models/model.json.gz`, which `extract()` then picks up automatically.

## Train (full)
```bash
python -m training.newsxlm --langs en,fa,ja --max-per-lang 4000 --out data/newsxlm     # gold labels (needs HF access)
python -c "from training.newsxlm import to_labels; to_labels('data/newsxlm','data/raw','data/raw/newsxlm_labels.jsonl')"
python -m training.run_pipeline --config configs/full.yaml                            # crawl RSS silver data + train + evaluate
```
Quick pipeline check on RSS data only (~5 min): `python -m training.run_pipeline --config configs/smoke.yaml`.
See `dev/DATA.md` for data sources and licences, `dev/ARCHITECTURE.md` for design, `benchmarks/RESULTS.md` for numbers.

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
