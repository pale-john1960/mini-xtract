# Data

All sources are public. Nothing raw is committed to the repository (`data/` is git-ignored).

| Source | What | Labels | Access | Notes |
|---|---|---|---|---|
| **NewsXLM** (`ispras-crawlers/newsxlm`) | 29,081 manually annotated news pages, 759 sites, 56 languages (en/fa/ja included); we take ≤ 400 per language | gold: title, publication_date, text, author via annotation text | `python -m training.newsxlm` (defaults: en,fa,ja · 400 pages · 600 MB budget) | ~48 GB on the hub because of screenshots; our loader reads only `language/site/url/html/annotations` columns and only row groups of the requested languages, then stops at the caps/budget. **The dataset card states no license — confirm your usage rights.** |
| **RSS feeds** (`training/feeds.py`) | live articles from public feeds in en/fa/ja + a few index pages as non-article negatives | silver: og:title / JSON-LD headline, datePublished, JSON-LD or meta author; body = JSON-LD/microdata `articleBody`, else consensus of trafilatura + readability + heuristic (used only when two agree at F1 ≥ 0.9) | automatic in the download step | polite delay, UA string; some hosts block bots (NHK, Asahi, Ars Technica returned 403 in our run) |
| **WebMainBench** (`opendatalab/WebMainBench`, Apache-2.0) | 7,809 pages with `main_html`; en 6,711, ja 48 | gold main content | HF jsonl | reserved for independent evaluation (not wired into training) |
| `williambrach/html-boilerplate-labeled` | 3,985 pages with block-level boilerplate labels (Dragnet/L3S/Readability/Scrapinghub) | block labels (en) | HF datasets-server | optional extra signal for the body head (not wired yet) |

## Cache layout (nothing is re-downloaded unless a check fails)
- `data/cache/manifest.json` — sha256, size and origin of every cached file (atomically written)
- `data/cache/newsxlm/<lang>/<uuid>.html.gz` — gold-labelled pages; `data/cache/newsxlm/labels.jsonl` — their gold fields;
  `data/cache/newsxlm/state.json` — finished shards and traffic used
- `data/cache/rss/<lang>/<sha>.gz` — RSS-crawled pages; `data/cache/rss/index.jsonl`, `labels.jsonl`
- `python -m training.newsxlm --verify` (or the **Verify cache** button) re-hashes everything; broken pages are
  removed and re-fetched on the next download. Finished shards are skipped; per-language caps
  (`newsxlm.max_per_lang`, default 400) and a transfer cap (`newsxlm.max_mb`, default 600 MB of shard reads) keep
the download bounded; the training data actually stored on disk is a few dozen MB (gzipped HTML).

## Troubleshooting the download
- `429 / Too Many Requests` (surfaced as `FileNotFoundError` by the HTTPS layer): Hugging Face rate-limits
  anonymous downloads. The loader now retries with backoff and resumes from the cache on the next run; to raise
  the limit set `HF_TOKEN` (free token: huggingface.co/settings/tokens) before starting, e.g.
  `HF_TOKEN=hf_xxx python -m minixtract.web`.
- The transport is plain HTTPS range reads on the resolve endpoint by default (the path that works everywhere);
  `MINIXTRACT_TRANSPORT=hf` switches to `huggingface_hub`'s `HfFileSystem`. Shards that keep failing are recorded in `data/cache/newsxlm/state.json` (`failed_shards`) and retried
  on the next run; 404 shards are recorded as `missing_shards` and skipped.

## Full training recipe
```bash
pip install -e ".[ml,data,baselines]"
python -m minixtract.web --train        # or the UI buttons: Download data → Train model
```
