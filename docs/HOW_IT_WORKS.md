# How mini-xtract works

This document explains what mini-xtract does, how it learns, and how you use it. It has two parts:

- **Part 1 — for everyone.** Plain language, no technical background needed.
- **Part 2 — technical details.** For readers who want to know what happens inside.

If you only read one thing: mini-xtract reads a web page and hands back the article inside it — the title, the
authors, the publication date and the main text — in English, Persian and Japanese. It learns to do this from
thousands of real pages that humans have marked up, and it runs entirely on your own computer.

---

## Part 1 — For everyone

### What problem does it solve?

A news page is mostly not article. Around the article there are menus, "related articles" boxes, cookie banners,
comment sections, footers, ads and share buttons. You want just the article. mini-xtract finds it.

Give it a page and it returns:

| What you get | Example |
|---|---|
| Is this an article at all? | yes / no, with a confidence |
| Title | "City opens three new parks along the river" |
| Authors | ["Mara Ellis"] |
| Publication date | 2026-12-30 (converted to the international calendar if the page used a Persian or Japanese date) |
| The article text | the paragraphs, in order |
| Which language | English, Persian (فارسی) or Japanese (日本語), and whether it reads right-to-left |

### The five steps

1. **Install.** One command puts the program on your computer.
2. **Open it.** It starts a small private web page on your own machine (nobody else can reach it) where all the
   buttons live.
3. **Download data.** It fetches example pages that come with human-made answers. This is the textbook the
   program will study. It is done once: anything already saved is checked and skipped.
4. **Train.** The program studies the examples and works out the clues that separate article text from everything
   else. A few minutes later it saves a "model" — the result of that study.
5. **Use it.** Paste a link or raw HTML into the page and read the extracted article.

### Where do the example pages come from?

All of the data is public and was labelled by people, not by machines:

| Source | What it is | How many pages |
|---|---|---|
| **NewsXLM** | News pages in 56 languages, each one marked by hand: this is the title, this is the body, this is the date, this is the author | about 400 English, 150 Persian, 100 Japanese |
| **Scrapinghub benchmark** | News pages with the correct article text | 181 |
| **WCXB benchmark** | Web pages with the correct main text, title, author and date | about 1,800 |
| **WebMainBench** | Pages with the correct main content | 545 (mostly English, some Japanese) |
| **Live news feeds** | Fresh articles collected from public news feeds in the three languages | about 100 |

In total that is a few thousand pages and well under 1 GB on your disk.

### How does it "learn"? (the short version)

Imagine showing someone thousands of pages where the article has been highlighted with a yellow marker. After a
while they notice patterns, without anyone telling them the rules:

- article paragraphs are long and contain almost no links;
- menus are short lines where nearly every word is a link;
- the title is usually the largest heading near the top, and it often matches the page title shown in the browser tab;
- dates sit near the title and look like dates ("12 دی 1404", "2026年12月30日", "Dec 30, 2026");
- author names are short, often near a "by" word or a profile link.

mini-xtract does the same thing, with numbers. For every piece of text on a page it measures about 160 clues —
how long it is, what share of its words are links, what kind of HTML element holds it, whether its neighbours look
like it, whether it matches the page title, and so on. Then it learns, from the marked-up examples, which
combinations of clues mean "article text" and which mean "boilerplate".

It learns one lesson per question: one for "is this the main article block?", one for "is this piece of text part
of the article?", one for "is this the title?", one for authors, one for dates, and one for "is this page an
article at all?".

### What happens when you give it a new page?

1. The page is broken into pieces of text (paragraphs, headings, list items).
2. For each piece, the clues are measured.
3. The six lessons are applied. Each gives a probability, for example "this paragraph is article text: 97 %".
4. The paragraphs are looked at in sequence: a run of confident paragraphs in the same block is kept; a lone
   confident line between two menus is treated with suspicion.
5. The title, authors and date are chosen from the short list of candidates, and the date is converted to a
   standard form.
6. The result is shown, together with a confidence score.

It works even before you train anything: without a model it falls back to simple hand-written rules (long,
link-free text is probably the article). Training is what makes it good.

### What does "Test" do?

Testing gives the model pages it has **never seen** and compares its answers with the human-made ones. Sites that
were held back during training are used first, because a model can look good on pages it memorised. You get the
body accuracy (how much of the article text it got exactly right), and how often the title, author and date were
correct. Each model you train keeps its own test result, so you can compare them and pick the best one.

### Why does the download sometimes wait?

The pages come from public servers. To be a good guest, mini-xtract asks for only the bytes it needs, reads
several files at a time, and waits when the server says "too many requests, come back in N seconds". It never
downloads a file twice, and you can stop it at any time and continue later. If a step fails (a server is down,
a site refuses), the others still finish and the log tells you which step to retry.

### What the buttons mean

| Button | What it does |
|---|---|
| **Download data** | Fetches the example pages. Each click reads up to 600 MB; if there is more to get, click again and it continues. |
| **Verify cache** | Re-checks every saved file. Broken ones are removed and fetched again next time. |
| **Train model** | Studies the examples and saves a new model. Every training run is kept, so older models stay available. |
| **Model menu** | Chooses which model to use: the newest trained one, an older one, the small demo model, or no model (rules only). |
| **Test** | Scores one model on pages it has not seen. |
| **Download** (next to a model) | Saves the model file to your computer. |
| **Hugging Face token** | Optional. A free key that lets you download faster from the dataset server. |

### If something goes wrong

| You see | What it means | What to do |
|---|---|---|
| `429 rate-limited … quota resets in Ns` | The dataset server asks you to wait | Nothing — it waits and continues by itself. Or add a free token in the Data card. |
| `step complete — download again to continue` | This chunk of the download is finished | Click **Download data** again. |
| `… failed — continuing with the other steps` | One source had a problem; the rest were saved | Click **Download data** again later to retry just that part. |
| `only the demo model is installed` | You have not trained yet | Click **Train model**. |
| A Persian or Japanese date looks wrong | Some calendars are approximate (for example the lunar Hijri calendar) | The result is flagged as approximate. |

---

## Part 2 — Technical details

### Contents
1. [Pipeline overview](#1-pipeline-overview)
2. [Parsing and block segmentation](#2-parsing-and-block-segmentation)
3. [Features](#3-features)
4. [Model and decisions](#4-model-and-decisions)
5. [Title, author and date](#5-title-author-and-date)
6. [Multilingual layer](#6-multilingual-layer)
7. [Data and labelling](#7-data-and-labelling)
8. [Training](#8-training)
9. [Evaluation](#9-evaluation)
10. [The downloader](#10-the-downloader)
11. [Model files, selection and the web API](#11-model-files-selection-and-the-web-api)
12. [Repository layout](#12-repository-layout)

### 1. Pipeline overview

```
raw HTML (bytes or str)
  │  minixtract/html.py      lenient parse, drop script/style/hidden, read <head> metadata (JSON-LD, OG, meta, lang/dir)
  ▼
lxml tree
  │  minixtract/blocks.py    paragraph-like units; <br><br> splits CJK blog paragraphs
  ▼
Block[]  ── every ancestor element ──►  Container[]
  │  minixtract/features.py  ~160 block features · ~80 container features · candidate features
  ▼
feature rows
  │  minixtract/model.py      LightGBM heads exported as JSON trees, NumPy inference, Platt-calibrated probabilities
  ▼
probabilities
  │  minixtract/extract.py    container argmax → HMM-smoothed block posteriors → cleanup → bodyText
  ▼
{ isArticle, title, authors[], publishedAt, bodyText, bodyConfidence, language, dir, markdown?, images[] }
```

Without a model file the same pipeline runs with a hand-written density/link-density scorer (heuristic mode), so
the package is useful out of the box and every trained model is a strict improvement over a known baseline.

### 2. Parsing and block segmentation

- `html.py` accepts bytes or text, honours the charset declared in `<meta>`, and removes `script`, `style`,
  `noscript`, `template` and `iframe`. Elements hidden by inline style or common hidden classes are flagged, not
  dropped, because "hidden" is itself a useful clue.
- Head metadata is collected once: `<title>`, Open Graph tags, JSON-LD (including `@graph` and slightly malformed
  JSON), microdata, `<html lang>` and `dir`.
- `blocks.py` cuts the visible text into blocks: `p`, headings, `li`, `blockquote`, `figcaption`, table cells and
  inline runs. In Japanese blogs paragraphs are often separated only by `<br><br>`; those runs are split into
  separate blocks so they can be scored individually.
- Every ancestor element of a block becomes a container candidate (`article`, `div`, `section`, …).

### 3. Features

Each block is described by about 160 numbers, grouped as follows:

| Group | Examples |
|---|---|
| Text statistics | length (log), words, characters per word, sentence-ending share, uppercase share, digit share |
| Links | share of words inside links, number of links, link-text patterns |
| Script ratios | Latin, Arabic, Han, Kana, Cyrillic shares; right-to-left flag |
| Element and position | tag one-hot, heading level, place in the document, distance to the `<h1>` and to the first paragraph |
| Context | whether the block sits inside `article`, `main`, `nav`, `header`, `footer`, `aside`, a form, a table, a list |
| Class and id words | `content`, `article`, `body`, `sidebar`, `comment`, `related`, `promo` — in English, Persian and Japanese (`متن`, `نویسنده`, `記事`, `関連`) |
| Neighbours and windows | averages over the 1, 2, 3 and 10 neighbours on each side (long articles come in runs) |
| Repeats | how many near-identical blocks exist elsewhere on the page (menus and footers repeat) |
| Metadata agreement | block equals `<title>`, `og:title`, the site name, or starts the meta description |
| Document | totals for the whole page (words, blocks, link density), used to normalise the others |

Containers get about 80 features: tag, class flags, section type, size (blocks, words, images, headings),
link density, share of the document's longest block, sentence-ending share and text density.

### 4. Model and decisions

Six gradient-boosted-tree heads (LightGBM), one per question:

| Head | Rows | Question |
|---|---|---|
| `page` | one per page | is this an article page? |
| `container` | one per candidate container | is this the element that holds the article? |
| `body` | one per block | is this block part of the article text? |
| `title` | one per title candidate | is this the title? |
| `author` | one per author candidate | is this an author? |
| `date` | one per date candidate | is this the publication date? |

Decision rules (`extract.py`):

1. **Container**: the container with the highest probability wins (ties go to the one with more words). Blocks
   outside it receive a strong penalty.
2. **Blocks**: each block's body probability becomes a score; a two-state hidden Markov model runs forward and
   backward over the sequence (probability of staying in the same state 0.97 / 0.95), so isolated confident blocks
   between boilerplate are demoted and runs of average blocks are promoted. Blocks with a smoothed posterior
   ≥ 0.5 are kept.
3. **Cleanup**: hidden blocks, blocks equal to the title or site name, short boilerplate lines and trailing link
   bars are removed; small gaps inside the article are filled.
4. **Fallback**: if the model selects no body, the heuristic scorer is used and the result is marked as heuristic.

The trees are exported to a compact JSON file and evaluated with NumPy, so inference needs no LightGBM
installation. The export is verified to reproduce LightGBM's raw scores exactly (`export_max_abs_diff` in the
model card). Probabilities are calibrated (Platt scaling) on out-of-fold scores.

### 5. Title, author and date

Candidates are collected from many places: `<title>`, `og:title`, `headline` in JSON-LD, `<h1>`–`<h3>`, microdata,
`<time>`, visible text near the top, "by …" patterns and profile links. Candidates are merged by normalised key and
ranked by the corresponding head. Dates are parsed by a deterministic parser and converted to `YYYY-MM-DD`:

- English and ISO formats, Unix timestamps, relative phrases (flagged, not used as absolute dates);
- Persian: Arabic-Indic and Persian digits, the Jalali (Solar Hijri) calendar converted to Gregorian, Hijri and
  Persian-Gregorian month names, Dari variants;
- Japanese: eras (令和, 平成, …), kanji numerals, year/month/day-only forms, 午前/午後.

Tabular Hijri dates are flagged `dateApproximate` because the calendar depends on moon sightings.

### 6. Multilingual layer

- Digits are folded (٠١٢ / ۰۱۲ / ０１２ → 012) for matching, while the output text keeps the original characters
  and Persian zero-width non-joiners (می‌شود).
- Language is detected from script counts (Kana → Japanese; Arabic script with Persian letters پ چ ژ گ ی ک →
  Persian), with `<html lang>` and `og:locale` as hints.
- Word counting and the body metric are script-aware: Japanese and Chinese use character bigrams, other languages
  use word tokens.
- Boilerplate and content vocabularies exist for English, Persian and Japanese.

### 7. Data and labelling

| Source | Labels | Quality | Storage |
|---|---|---|---|
| NewsXLM (`ispras-crawlers/newsxlm`) | title, date, author, body per page, made by people | gold | `data/cache/newsxlm/<lang>/<id>.html.gz` + `labels.jsonl` |
| Scrapinghub benchmark | body, URL | gold | `data/cache/bench/scrapinghub/` |
| WCXB benchmark | title, author, date, main content | gold | `data/cache/bench/wcxb/` |
| WebMainBench (545 subset) | main content, title/date when present | gold | `data/cache/bench/webmainbench/` |
| RSS crawl + reference URL list | title/date/author from structured metadata; body from JSON-LD or agreement of two independent extractors | silver | `data/cache/rss/<lang>/<sha>.gz` |

Every stored page is gzip-compressed, hashed (SHA-256) and recorded in `data/cache/manifest.json`. "Verify cache"
re-hashes everything and removes only files that fail.

Block labels for training are derived from the page labels: a block is positive when at least 65 % of its tokens
overlap the reference body, negative at 20 % or less, and ignored in between (ambiguous boundaries teach nothing).

### 8. Training

```
labels.jsonl + cached pages ─► feature rows (parquet per head) ─► LightGBM, GroupKFold by site ─► export JSON ─► model card
```

- Sites are the grouping unit: all pages of a site are in the same fold, so the model is always tested on sites it
  has never seen (no leakage of a site's layout into validation).
- The web UI additionally holds out every third site completely (`--exclude-groups`); those sites are stored in the
  model (`excluded_groups`) and are the ones **Test** reports first.
- Early stopping on the validation fold; out-of-fold scores give the model card's AUC and F1 per head and are
  used for calibration.
- Each run writes `minixtract/models/model.json.gz` (the latest) and a timestamped copy `model-YYYYMMDD-HHMMSS.json.gz`
  with its own card. The model metadata records the trainer, the data directory, per-head metrics and the held-out
  sites.

### 9. Evaluation

- Body: token-level F1 between predicted and reference text (character bigrams for Japanese/Chinese); a page
  passes at F1 ≥ 0.9.
- Title: correct when token F1 with the reference title is ≥ 0.9; author: exact set match; date: exact day.
- "all four": body pass and title, date and author correct on the same page.
- **Test** runs the chosen model on the held-out sites first, then on all labelled pages, with the no-model
  heuristic alongside for comparison. Results are stored per model in `data/evaluations/<id>.json`.

### 10. The downloader

The NewsXLM dataset is about 48 GB because every page is stored three times with a screenshot. mini-xtract never
downloads it. For each of the 165 parquet shards it:

1. sends **one** request through Hugging Face's rate-limited resolver to obtain a signed link to the file storage,
   then reads all further byte ranges directly from storage;
2. reads the last 64 KB (the parquet footer), which contains each row group's column statistics;
3. skips every row group whose language range (min/max from the footer) cannot contain a wanted language, with no
   further request;
4. reads the `language` column only for row groups that may match, then `html` and `annotations` for the ones that do.

Four shards are read in parallel; pages are stored in shard order. A shard with nothing wanted costs two requests
and about 0.07 MB. Rate limits (`HTTP 429`) are answered by waiting exactly the reset time the server reports.
Progress per click is capped at 600 MB (a "step"); reruns skip finished shards. Nothing is ever skipped for good:
a 404 is skipped for that run only, and a bad token or a blocked network stops the run with one clear message.

Benchmark archives (Scrapinghub, WCXB, WebMainBench) are downloaded once with resume support into
`data/downloads/`. If a step fails, the others still run and the result lists the warnings.

### 11. Model files, selection and the web API

- `minixtract/models/*.json.gz` — every file is a selectable model; its id is the file name without `.json.gz`.
  Only names matching `[A-Za-z0-9._-]+` that resolve inside that directory are accepted.
- `GET /api/status` — model, list of models (with test results), data counts, settings, running job.
- `POST /api/extract` — `{html | html_b64 | url, model: "auto" | "heuristic" | <id>, lang?, markdown?, blocks?}`.
- `GET /api/models/<id>/file` — download a model file.
- `POST /api/job/{download,train,verify,evaluate}` and `POST /api/job/cancel` — background jobs with a live log.
- `POST /api/settings` — the optional Hugging Face token, stored in `data/settings.json` (mode 600, masked in the UI).

The server binds to `127.0.0.1` only. URL fetching rejects private addresses and pages over 5 MB.

### 12. Repository layout

```
minixtract/            the library: html, blocks, features, metadata, model, extract, dates/{common,en,fa,ja}, cli
minixtract/models/     model files (smoke demo model is bundled; trained models appear here)
minixtract/web/        the local web UI (standard-library HTTP server, jobs, single-file page)
training/              downloader (newsxlm.py, benchmarks.py, feeds.py), cache, labelling, dataset, train, evaluate
configs/               full.yaml (defaults), smoke.yaml (quick check)
tests/                 unit tests (cache, downloader with a local HTTP server, dates, extraction, web API)
docs/                  this document
dev/                   PLAN, DEVLOG, HANDOFF, ARCHITECTURE, DATA, BENCHMARKS, REFERENCE
benchmarks/            evaluation tables written by training runs
```

Further reading: `dev/ARCHITECTURE.md` (module-by-module notes), `dev/DATA.md` (datasets and the downloader log),
`dev/BENCHMARKS.md` (scoring method and reference numbers), `dev/REFERENCE.md` (notes on the reference library
this project set out to beat).
