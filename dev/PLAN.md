# mini-xtract — Plan

> Status legend: `[ ]` todo · `[~]` in progress · `[x]` done · `[!]` blocked/needs user
> Keep this file updated as work proceeds. Start here, then read `HANDOFF.md` and `DEVLOG.md`.

## 0. Goal

Build **mini-xtract**: a local, CPU-only library that extracts a structured article from raw HTML:

```
INPUT  raw HTML string (<html>...</html>)  (+ optional URL)
OUTPUT { isArticle, title, authors[], publishedAt, bodyText, bodyConfidence,
         language, description, markdown?, images[] }        # superset of the reference schema
```

Target languages: **English, Persian (fa), Japanese (ja)** — must *outperform* the reference
(https://webxtract.taekim.dev/, MIT, npm `webxtract` 0.0.7) on those languages.
Model size is not a priority; accuracy is. Training uses only **publicly available online datasets**.
The user runs the full training locally; our job is a correct, proven, runnable pipeline.

## 1. What the reference does (reverse-engineered from its source — see `dev/REFERENCE.md`)

- Splits HTML into text *blocks* ("rows"), computes ~137 block features + container features,
  and trains many tiny `HistGradientBoostingClassifier` heads (title / author / date / root / body
  semantic / body structure / passage / intent) with 12–54 trees each, exported quantized (99.8 KB gzip).
- Body = argmax container + blocks with p ≥ 0.5, plus hand-written cleanup (links, lists, tables, media).
- Training corpus is mostly **private** (RSS feeds, WCXB); only the boilerplate corpus is public.
- Benchmarks itself on NewsXLM (56 languages) and WebMainBench.

### Where the reference is weak (= our opportunity)
| Area | Reference | Evidence |
|---|---|---|
| Persian / RTL | **no support**: no Arabic-Indic digits (۰-۹), no Jalali (Solar Hijri) calendar, no Persian month names, no Persian boilerplate vocabulary | source: `dates.js`, `features.js` |
| Persian body F1 | 75.0 % pass-rate vs Readability/Trafilatura 96.9 % | NewsXLM fa (32 pages) |
| Japanese body F1 | **25.0 %** pass-rate vs Trafilatura 37.5 % | NewsXLM ja (32 pages) |
| Japanese dates | only `YYYY年M月D日`; no eras (令和/平成…), no kanji numerals, no month-day-only | source: `dates.js` |
| Boundary decision | flat 0.5 threshold + heuristics | source: `index.js` |
| Non-Latin word counting | ad-hoc (Han = 0.5 word) | source: `html-tree.js` |

## 2. Architecture decisions

| Decision | Choice | Why |
|---|---|---|
| Language | **Python 3.10+** (package `minixtract`) | ML stack (LightGBM/sklearn), lxml, datasets |
| HTML parsing | `lxml.html` (lenient, fast, charset-aware for bytes input) | robust DOM; "no DOM" was a browser constraint of the reference, not needed here |
| Learner | **LightGBM** GBDT per head (size unconstrained) | strong on tabular features, fast CPU training |
| Inference runtime | LightGBM if installed, else **pure-NumPy predictor** on an exported compact JSON | install-free inference, easy auditing |
| Body decision | container GBDT + block GBDT + **2-state HMM smoothing** over the block sequence + gap bridging | more robust boundaries than a flat threshold |
| Metadata | candidate generation (JSON-LD, OG, meta, microdata, `<time>`, visible text) → GBDT rankers; dates parsed by a **deterministic multilingual parser** | learnable but auditable |
| Unicode | NFKC-normalised copy for features; original text preserved for output (ZWNJ U+200C kept) | Persian correctness |
| Fallback | heuristic extractor (density/link-density) used when no model file is present | package works out of the box |
| Splits | GroupKFold by registrable domain | no site leakage |

## 3. Repository layout

```
minixtract/            library (html, blocks, features, dates/{common,en,fa,ja}, metadata, model, extract, cli)
minixtract/models/     exported model files (smoke model committed; full model trained by user)
training/              download, labels, build_dataset, train, evaluate, configs
benchmarks/            generated results (markdown)
dev/                   PLAN.md, HANDOFF.md, DEVLOG.md, ARCHITECTURE.md, DATA.md, BENCHMARKS.md, REFERENCE.md
tests/                 unit tests + fixtures (en/fa/ja)
tools/                 git_ssh.py (Paramiko SSH shim for sandboxes without ssh), setup_ssh.sh
examples/              small sample pages
```

## 4. Data plan (all public)

| # | Dataset | What it gives us | Languages | License / notes | Status |
|---|---|---|---|---|---|
| D1 | **NewsXLM** `ispras-crawlers/newsxlm` (HF) — 29,081 pages, 759 sites, manually annotated xpath labels: title, publication_date, text, author, tag | gold labels for all heads | 56 langs incl. fa/ja | no license stated on card → flag to user | parquet shards readable with column projection (skip screenshot/html_en/html_wtl/elements_metadata) |
| D2 | **WebMainBench** `opendatalab/WebMainBench` (HF) — 7,809 pages, `main_html` | independent body evaluation | en 6,711, ja 48, +44 | Apache-2.0; evaluation-only | jsonl |
| D3 | **html-boilerplate-labeled** `williambrach/html-boilerplate-labeled` (HF) — Dragnet/L3S/Readability/Scrapinghub blocks | block-level boilerplate labels | en | public | used by the reference too |
| D4 | **Trafilatura evaluation corpus** (Zenodo) | HTML + title/author/date/text labels | multi | CC-BY (verify) | verify record id |
| D5 | **Scrapinghub article-extraction-benchmark** (GitHub) | HTML + title/authors/date/articleBody | en | public | verify URL |
| D6 | **CC-NEWS / Common Crawl WARC** (S3) + distant supervision (JSON-LD `articleBody`, microdata, OG/meta; trafilatura+readability agreement) | scale for fa/ja/en where gold data is thin | all | Common Crawl terms | optional, second pass |

Labelling: block label = token-overlap of block text with the gold `text` annotation (≥ 0.65 overlap → positive,
as in the reference), with NewsXLM xpaths giving exact node alignment where available.

## 5. Phases

### P0 — Setup & docs  ✅
- [x] SSH key + verified GitHub host key, Paramiko git-ssh shim (`tools/`), repo cloned, plan written
- [x] Reference analysed (`dev/REFERENCE.md`)

### P1 — Core library  ✅
- [x] html.py / blocks.py / features.py / metadata.py / model.py / extract.py / cli.py, heuristic fallback, tests

### P2 — Multilingual layer  ✅
- [x] dates: digits (Arabic-Indic/Persian/full-width), Jalali→Gregorian, tabular Hijri (flagged approximate), Persian + Dari + Hijri +
      Persian-Gregorian month names, Japanese eras/kanji numerals/午後, English/ISO/epoch; relative phrases flagged
- [x] language detection (fa vs ar via Persian yeh/kaf + پچژگ; ja via kana), ZWNJ preserved, CJK word counting, ja bigram metric
- [x] en/fa/ja class + boilerplate vocabulary in features; 55 tests

### P3 — Data pipeline  ✅ (NewsXLM loader written, not runnable from this sandbox)
- [x] RSS crawler (en/fa/ja) + index pages as negatives; silver labels (metadata, JSON-LD articleBody, consensus body)
- [x] feature datasets (block / container / title / author / date / page), GroupKFold by registrable domain
- [x] `training/newsxlm.py`: parquet column projection + language row-group filter, resumable, → labels converter
- [x] downloader hardened for HF rate limits (own HTTP range reader, explicit statuses, 429 = wait/retry, token field) —
      a *successful* HF shard read still cannot be exercised from the sandbox IP (429); verified against a local range server
- [!] **run the NewsXLM download on your machine** (see dev/DATA.md)
- [ ] wire WebMainBench (en/ja) as an independent evaluation set
- [ ] optional: html-boilerplate-labeled block labels; CC-NEWS distant labels

### P4 — Training  ✅ smoke · ⏳ full (user-run)
- [x] LightGBM heads (body, container, title, author, date, page), early stopping, Platt calibration on OOF,
      export to NumPy trees (verified identical to LightGBM raw scores), model card
- [x] smoke run on 104 RSS pages (en/fa/ja) → `minixtract/models/smoke.json.gz` (91 KB) + `SMOKE_MODEL_CARD.md`
- [ ] full run with NewsXLM gold labels (`configs/full.yaml`) — one command on the user's machine

### P5 — Evaluation  ✅
- [x] body F1 (tokens / ja bigrams), pass@0.90, title/author/date accuracy, all-4, isArticle; baselines trafilatura + readability
- [x] site-level holdout in `run_pipeline` (every 3rd registrable domain excluded from training)
- [x] `benchmarks/RESULTS.md` generated

### P6 — Polish & handoff  ✅ (this commit)
- [x] README quick start, dev docs (ARCHITECTURE, DATA, BENCHMARKS, REFERENCE, HANDOFF, DEVLOG)

### P7 — Straight-to-work flow + Web UI + small persistent data  ✅
Goal: `pip install` → `python -m minixtract.web` → **Download data** → **Train** → extract in the same page.
- [x] `training/cache.py`: content-addressed cache (`data/cache/`) with sha256 + gzip/parse verification;
      `ensure()` never re-downloads a verified file; `verify()` drops only broken entries for re-fetch
- [x] `training/newsxlm.py`: per-page cache files, labels written during download, shard state, traffic budget
      (`--max-mb 600`) and per-language caps (`--max-per-lang 400`) so the whole download stays < 1 GB
- [x] RSS crawl: same cache/verify; skip existing pages
- [x] `minixtract/web/`: stdlib server on 127.0.0.1 (`server.py`), background jobs (`jobs.py`: download/train
      with log + progress), API: extract (html/base64/url), batch, status, examples, jobs
- [x] `minixtract/web/index.html`: self-contained UI (inline CSS/JS, light/dark, RTL/CJK aware): URL / paste /
      drop files, example chips EN·FA·JA, article view with confidence meters and date-conversion badge,
      tabs Text·Markdown·JSON·Blocks (per-block probability), Model & Data panel with live log
- [x] CLI: `python -m minixtract.web` (serve + open browser), `--download`, `--train`, `--setup`
- [x] tests: cache verify/refetch with a synthetic parquet shard; API smoke tests; UI screenshot check
- [x] docs: README quick start, ARCHITECTURE (UI), DEVLOG, HANDOFF

### P8 — Download reliability + model selection  ✅
- [x] `HttpRangeFile` (training/newsxlm.py): range reads with one logged status line per request, identity encoding,
      backoff on 429/5xx, `HttpError(status)`; classification by real status (cause + context chain)
- [x] never a permanent skip: 404 per run only; 401/403 stop once; two rate-limited shards → actionable stop;
      `failed_shards` cleared on success; old `missing_shards` ignored
- [x] Hugging Face token field (Data card) → `data/settings.json` (0600), masked in UI/logs; `HF_TOKEN` fallback
- [x] model registry: timestamped copy per training run, `/api/status.models`, `model` id in `/api/extract`
      (validated; resolves inside `minixtract/models/` only), UI Model menu with created/size/body F1, delete copies
- [x] tests: `tests/test_download_http.py` (local range server), `tests/test_web_models.py`; 84 tests, ~12 s

### P9 — Frugal download + step-wise budget + model testing  ✅
- [x] resolver-once per shard (signed storage link cached), suffix-range size/footer probe, `RateLimit` reset waits,
      browser-like headers (`MINIXTRACT_UA`), token only ever sent to the resolver
- [x] `max_mb` = step per click (resumable, "click again to continue"), never a permanent stop; per-language target
      unchanged (400 → ~1,200 pages, well under 1 GB extracted data)
- [x] evaluate job + **Test** buttons; per-model results in the Model panel and Report; clean job consoles
- [x] RSS crawler uses browser-like headers
- [x] full HF read verified from the sandbox on 2027-01-01 (resolve → storage, footer statistics, fa/ja pages)
- [x] user's real log (2026-12-31): HTTP path OK; fa/ja = 0 because the dataset is sorted by language blocks and the
      early stop ended before the Persian block → footer-statistics skipping, 4 parallel readers, no early stop
- [x] "stopping" jobs block new jobs (Train started while the download thread was still crawling)
- [x] readable Train log; Test reports held-out sites separately; no `tabulate` crash; LightGBM warning spam gone

### P10 — Benchmark gold data, model download  ✅
- [x] `training/benchmarks.py`: Scrapinghub (181), WCXB (1,842), WebMainBench 545 (545) as extra gold training
      data; one-time resumable archives in `data/downloads/`; labels in `bench/labels.jsonl`
- [x] model file download per model; model list refreshes on focus; missing model → message + Auto
- [x] download job `NameError` fixed; 93 tests

### Next steps (recommended order)
1. Run the NewsXLM download + full training on a machine with HF access; check `MODEL_CARD.md` OOF metrics.
2. Evaluate on NewsXLM fa/ja with the reference's protocol (pass@0.90) and compare with `dev/BENCHMARKS.md`.
3. Speed: cache class-flag regexes per element, vectorise windows (~5× expected).
4. Add WebMainBench evaluation and, if fa/ja gold data is thin, CC-NEWS distant labels.

## 6. Risks / open questions
- NewsXLM license is not stated → user must decide on use; code keeps sources pluggable.
- HF rate limits from this sandbox → downloader must be resumable and polite; the user runs it locally.
- Gold `text` in NewsXLM may omit headings/captions → label tolerance to tune (0.65 overlap + xpath alignment).
- Japanese gold text may include/exclude `<br>`-run paragraphs → test fixtures needed.
