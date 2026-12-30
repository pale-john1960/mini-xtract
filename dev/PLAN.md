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

### P0 — Setup & docs (this commit)
- [x] SSH key installed, GitHub host key verified, Paramiko git-ssh shim, repo cloned
- [x] Reference source cloned to `ref/` (outside repo) and analysed
- [x] Plan written

### P1 — Core library (language-agnostic)
- [ ] `html.py`: bytes/str → DOM, charset detection, drop script/style/noscript/template/iframe, hidden-element flags
- [ ] `blocks.py`: block segmentation (leaf text blocks + inline runs, `<br>` paragraph runs for CJK blogs), containers
- [ ] `features.py`: block / container / page / metadata-candidate feature vectors (feature names exported with the model)
- [ ] `metadata.py`: candidates for title / authors / date (JSON-LD incl. `@graph`, OG, twitter, meta names, microdata, `<time>`, visible headings/bylines/datelines)
- [ ] `model.py`: compact export format + NumPy predictor (+ LightGBM fast path)
- [ ] `extract.py`: pipeline → output dict; heuristic fallback
- [ ] `cli.py`: `python -m minixtract page.html --json`
- [ ] tests on fixtures

### P2 — Multilingual layer (the differentiator)
- [ ] `dates/common.py`: digits (ASCII, Arabic-Indic ٠-٩, Persian ۰-۹, full-width), ISO/RFC3339, epoch, `YYYY/MM/DD` vs `DD/MM/YYYY` disambiguation
- [ ] `dates/fa.py`: Jalali (Solar Hijri) → Gregorian (own arithmetic), Persian month names (فروردین… اسفند), `YYYY/MM/DD` Jalali detection by range, Hijri lunar month names (flagged approximate), relative phrases
- [ ] `dates/ja.py`: eras (令和/平成/昭和/大正/明治/西暦), 年月日, kanji numerals, 時分, month-day-only, 拍手/更新 markers
- [ ] `dates/en.py`: month names, "Published", AP/Chicago styles
- [ ] script/language detection: Latin vs Arabic script (fa/ar) vs Kana/Han → `language` output; `<html lang>`/`og:locale` priors
- [ ] word counting: whitespace tokens (en/fa, ZWNJ kept inside words), CJK chars; metrics: en/fa token-F1, ja char-bigram F1
- [ ] boilerplate vocabulary (en/fa/ja) as feature regexes (مطالب مرتبط، نظرات، برچسب‌ها … / 関連記事、コメント、広告 …)
- [ ] tests for every parser (table-driven)

### P3 — Data pipeline
- [ ] `training/download.py`: NewsXLM (parquet column projection, language filter, resumable), WebMainBench, D3–D5, optional CC-NEWS
- [ ] `training/labels.py`: gold xpaths/text → block labels; metadata labels
- [ ] `training/build_dataset.py`: HTML → feature rows → parquet cache (per language)
- [ ] `training/splits.py`: GroupKFold by registrable domain; frozen test sets (NewsXLM fa/ja/en by site, WebMainBench en/ja)

### P4 — Training
- [ ] `training/train.py`: heads (body-block, container, title, author, date, isArticle) with class weights, early stopping, calibration
- [ ] export → `minixtract/models/model.json.gz` (+ `feature_names`, `model_card`)
- [ ] **smoke run** on a small sample (≈60–100 pages/lang) to prove end-to-end; commit smoke model
- [ ] `configs/en_fa_ja.yaml`: full-training config for the user

### P5 — Evaluation & benchmarks
- [ ] `training/evaluate.py`: token-F1 (en/fa) / char-bigram F1 (ja), pass@0.90, field accuracy, all-four
- [ ] baselines: trafilatura, readability-lxml, reference `webxtract` via Node (optional adapter)
- [ ] `benchmarks/RESULTS.md` generated

### P6 — Polish & handoff
- [ ] README quick start (install, extract, train, evaluate)
- [ ] dev docs finalised (ARCHITECTURE, DATA, BENCHMARKS, REFERENCE, HANDOFF, DEVLOG)
- [ ] push all; tag `v0.1.0-smoke`

## 6. Risks / open questions
- NewsXLM license is not stated → user must decide on use; code keeps sources pluggable.
- HF rate limits from this sandbox → downloader must be resumable and polite; the user runs it locally.
- Gold `text` in NewsXLM may omit headings/captions → label tolerance to tune (0.65 overlap + xpath alignment).
- Japanese gold text may include/exclude `<br>`-run paragraphs → test fixtures needed.
