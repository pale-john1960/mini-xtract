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

| **Scrapinghub article-extraction-benchmark** (MIT) | 181 news pages | gold body + url | `training/benchmarks.py` (part of the download step) | archive saved once in `data/downloads/scrapinghub.tar.gz` (29 MB) |
| **WCXB** web-content-extraction-benchmark (CC-BY-4.0) | 1,842 pages (mostly English) | gold title, author, date, main content | same | `wcxb.tar.gz` (82 MB) |
| **WebMainBench 545** (Apache-2.0) | 545 pages: en 465, zh 69, ja 8, others 3 | gold main content (+ title/date when present) | same (`webmainbench: "545"` in the config; `"full"` = 7,809 pages, `"off"`) | `webmainbench_545.jsonl` (109 MB); these are the datasets the user's reference project used |

Benchmark pages are stored in the cache as `bench/<source>/<id>.gz` with labels in `bench/labels.jsonl` (same
schema as the other sources). Archives in `data/downloads/` are downloaded once with resume support and never
again; if you already have them, copy them there. Total extra download ≈ 220 MB, total gold pages ≈ 2,570.

## How the NewsXLM download works (and what the log shows)
The loader never downloads the ~48 GB dataset. For every parquet shard it opens the file over HTTP with **range
requests** (`training/newsxlm.py: HttpRangeFile`), reads the parquet footer (one request for the last 64 KB, which also
reports the file size), and uses the **language min/max statistics stored in the footer** to rule out row groups
without any further request (the dataset is sorted by language, so most row groups are single-language). Only row
groups that may contain a wanted language are read (`language` column first, then `html`/`annotations`). Shards are
read by 4 threads in parallel; a shard without wanted languages costs 2 requests (resolve + footer).

**The dataset is sorted in language blocks** (checked on 2026-12-31 by sampling rows and verified with real shard
reads on 2027-01-01): rows 0–100 Bulgarian, 200–10,300 English, 10,400–13,200 Russian, then **Persian and Japanese
in shards ~73–79** (146 fa + 96 ja gold pages found there in 5 s / 7.9 MB), then Arabic, Spanish, French, … with
many small blocks near the end. The loader reads all shards and never stops early on "empty" ones. A shard without
wanted languages costs 2 requests (resolve + footer) and ~0.07 MB. Some NewsXLM "fa" rows come from Afghan sites
and are Pashto/Dari rather than Iranian Persian.

**Why one "resolve" per shard.** Hugging Face meters its *resolver* links (anything with `/resolve/`) per IP address
(anonymous) or per account (token), in 5-minute windows; storage (CDN) reads are not metered that way. So the first
request of a shard resolves the signed storage link once, and every further range read of that shard goes straight to
storage. A shard costs **1 metered request** instead of 10–17. Every request is one console line with its real result:

```
open [transport=https]: https://huggingface.co/datasets/ispras-crawlers/newsxlm/resolve/refs%2Fconvert%2Fparquet/default/train/0031.parquet
  resolve 0031.parquet -> 302 -> <storage host> (signed link valid 55 min; the remaining reads of this shard go straight to storage)
  GET 0031.parquet [bytes=-65536] -> 206 65,536 B (file tail: size + parquet footer)
  shard: 176 rows in 6 row group(s); looking for ['en', 'fa', 'ja']
  5/6 row group(s) ruled out by the footer statistics (no request needed)
  row group 3/6: {'en': 12, 'ja': 3} wanted rows — reading html+annotations
  GET 0031.parquet [bytes=312345600-312410623] -> 206 65,024 B
  cache: writing .tmp-9f21c3ab.html.gz → newsxlm/en/<uuid>.html.gz (184,221 B raw)      # temp file, same folder
  cache: saved newsxlm/en/<uuid>.html.gz ← 31,204 B gz (sha256 1b2c3d4e5f, from https://huggingface.co/…/0031.parquet)
  downloaded 9.42 MB in 7 request(s): 1 to the rate-limited resolver, 6 straight to storage
[32/165] +14 pages (11.3s, traffic 203 MB) total={'en': 201, 'fa': 44, 'ja': 39}
```

Requests carry browser-like headers (`User-Agent`, `Accept`, `Accept-Language`; override with `MINIXTRACT_UA`).
Hugging Face accepts any client — its limit is per IP, not per User-Agent — but news sites crawled for RSS pages often
reject unknown bots, so the crawler uses the same headers.

**Every stored file is checked.** Pages are only stored if they parse as HTML (> 500 bytes, contains `<`), each file's
sha256 is recorded, and **Verify cache** (or `python -m training.newsxlm --verify`) re-hashes everything; broken files
are removed and fetched again. Shard bytes are parsed by the parquet reader, so corrupt reads fail loudly instead of
producing bad pages.

**Steps, not a hard limit.** Each click on **Download data** reads up to `newsxlm.max_mb` (default 600 MB) from the
dataset in one step and then stops with "step complete". Click again to continue: finished shards are skipped, nothing
is downloaded twice. The target is `newsxlm.max_per_lang` gold pages per language (default 400 → ~1,200 pages, well
under 1 GB of extracted training data). To train on more, raise `max_per_lang` in `configs/full.yaml` and keep stepping.

`state.json` (`data/cache/newsxlm/`): `done_shards` (never read again), `traffic_bytes` (read in all steps so far),
`failed_shards` (last error per shard; retried on the next run and removed once a shard succeeds) and
`skipped_shards` (per run: shards that answered 404). **No shard is ever skipped permanently.**

## Troubleshooting the download
- **`429 rate-limited (resolver quota per IP), quota resets in Ns`** — Hugging Face limits resolver requests per IP.
  The loader waits exactly the reset time Hugging Face reports (`RateLimit` header; otherwise 10 → 20 → 40 → 60 → 90 s),
  retries automatically, resumes from the cache, and if two shards in a row stay rate-limited it stops with a message
  instead of looping through all shards. Cached pages are kept; clicking **Download data** again continues.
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
