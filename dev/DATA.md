# Data

All sources are public. Nothing raw is committed to the repository (`data/` is git-ignored).

| Source | What | Labels | Access | Notes |
|---|---|---|---|---|
| **NewsXLM** (`ispras-crawlers/newsxlm`) | 29,081 manually annotated news pages, 759 sites, 56 languages (en/fa/ja included) | gold: title, publication_date, text, author via annotation text | `python -m training.newsxlm --langs en,fa,ja --max-per-lang 4000` | ~48 GB on the hub because of screenshots; our loader reads only `language/site/url/html/annotations` columns and only row groups of the requested languages (resumable, `state.json`). **The dataset card states no license — confirm your usage rights.** |
| **RSS feeds** (`training/feeds.py`) | live articles from public feeds in en/fa/ja + a few index pages as non-article negatives | silver: og:title / JSON-LD headline, datePublished, JSON-LD or meta author; body = JSON-LD/microdata `articleBody`, else consensus of trafilatura + readability + heuristic (used only when two agree at F1 ≥ 0.9) | `python scripts/crawl_smoke.py 8` or `python -m training.run_pipeline --config configs/smoke.yaml` | polite delay, UA string; some hosts block bots (NHK, Asahi, Ars Technica returned 403 in our run) |
| **WebMainBench** (`opendatalab/WebMainBench`, Apache-2.0) | 7,809 pages with `main_html`; en 6,711, ja 48 | gold main content | HF jsonl | reserved for independent evaluation (not wired into training) |
| `williambrach/html-boilerplate-labeled` | 3,985 pages with block-level boilerplate labels (Dragnet/L3S/Readability/Scrapinghub) | block labels (en) | HF datasets-server | optional extra signal for the body head (not wired yet) |

## Files
- `data/raw/index.jsonl` — crawled pages: url, lang, kind (article/index), feed, sha, file, host
- `data/raw/<lang>/<sha>.html` — raw HTML
- `data/raw/labels.jsonl` — silver labels per page (title, date, authors, body, body_source)
- `data/newsxlm/<lang>.jsonl` + `data/raw/newsxlm_labels.jsonl` — gold labels from NewsXLM
- `data/features/<head>.parquet` — feature rows for body (file `block`), container, title, author, date, page

## Full training recipe
```bash
pip install -e ".[ml,data,baselines]"
python -m training.newsxlm --langs en,fa,ja --max-per-lang 4000 --out data/newsxlm     # needs HF access
python -c "from training.newsxlm import to_labels; to_labels('data/newsxlm','data/raw','data/raw/newsxlm_labels.jsonl')"
python -m training.run_pipeline --config configs/full.yaml --skip-crawl                 # RSS silver + NewsXLM gold
```
