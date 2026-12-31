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
  (`newsxlm.max_per_lang`, default 400) and a data budget (`newsxlm.max_mb`, default 600 MB — the total amount of
  dataset data read for training) keep the download bounded; the training data actually stored on disk is a few
  dozen MB (gzipped HTML). `data/settings.json` (next to the cache) holds the optional Hugging Face token.

## How the NewsXLM download works (and what the log shows)
The loader never downloads the ~48 GB dataset. For every parquet shard it opens the file over HTTP with **range
requests** (`training/newsxlm.py: HttpRangeFile`), reads the parquet footer, scans the small `language` column of
each row group, and fetches the `html`/`annotations` columns only for row groups that contain a wanted language.
Every request is one console line with its real result, e.g.

```
open [transport=https]: https://huggingface.co/datasets/ispras-crawlers/newsxlm/resolve/refs%2Fconvert%2Fparquet/default/train/0031.parquet
  GET 0031.parquet [bytes=0-0] -> 206 1 B via <cdn host> (1 redirect)
  GET 0031.parquet [bytes=312345600-312410623] -> 206 65,024 B
  shard: 176 rows in 4 row group(s); scanning language column for ['en', 'fa', 'ja']
  row group 1/4: {'en': 12, 'ja': 3} wanted rows — reading html+annotations
  cache: writing .tmp-9f21c3ab.html.gz → newsxlm/en/<uuid>.html.gz (184,221 B raw)      # temp file, same folder
  cache: saved newsxlm/en/<uuid>.html.gz ← 31,204 B gz (sha256 1b2c3d4e5f, from https://huggingface.co/…/0031.parquet)
  downloaded 9.42 MB in 7 request(s)
[32/165] +14 pages (11.3s, traffic 203 MB) total={'en': 201, 'fa': 44, 'ja': 39}
```

`state.json` (`data/cache/newsxlm/`): `done_shards` (never read again), `traffic_bytes` (budget used),
`failed_shards` (last error per shard; retried on the next run and removed once a shard succeeds) and
`skipped_shards` (per run: shards that answered 404). **No shard is ever skipped permanently.**

## Troubleshooting the download
- **`429 rate-limited; waiting Ns`** — Hugging Face limits anonymous downloads per IP. The loader waits and retries
  automatically (10 → 20 → 40 → 60 → 90 s per request, honouring `Retry-After`), resumes from the cache, and if two
  shards in a row stay rate-limited it stops with a message instead of looping through all shards. Cached pages are
  kept; clicking **Download data** again continues where it stopped.
  To raise the limit, create a free read-access token at <https://huggingface.co/settings/tokens> and paste it into
  the **Hugging Face token** field of the Data card (stored in `data/settings.json`, mode 600, never shown again,
  used only for this download) — or set `HF_TOKEN` in the environment before starting the server.
- **`missing (HTTP 404)`** — only a genuine 404 is reported as missing; it is skipped for this run.
- **`auth (HTTP 401)` / `forbidden (HTTP 403)`** — the run stops at once: the saved token was rejected (fix or remove
  it in the Data card) or the network blocks huggingface.co.
- Earlier versions used a generic HTTP filesystem that wrapped a 429 as `FileNotFoundError`, so shards were wrongly
  recorded as `missing_shards` and skipped. Current versions ignore that key (it is removed from `state.json` on the
  next run) and those shards are read again.
- `MINIXTRACT_TRANSPORT=hf` switches to `huggingface_hub`'s `HfFileSystem` (same token); the default is our own
  range reader, which is the recommended path.
- `python -m training.newsxlm --verify` (or **Verify cache**) re-hashes every cached page; broken ones are removed
  and re-fetched on the next download.

## Full training recipe
```bash
pip install -e ".[ml,data,baselines]"
python -m minixtract.web --train        # or the UI buttons: Download data → Train model
```
