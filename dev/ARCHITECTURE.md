# Architecture

```
raw HTML ──parse_html──► lxml tree + head metadata (JSON-LD, OG, meta, <html lang/dir>)
          ──extract_blocks──► Block[]  (paragraph-like units with context; <br><br> splits CJK blog paragraphs)
          ──PageContext / build_containers──► containers (every ancestor of a block)
          ──features──► block rows (~160) · container rows (~80) · candidate rows (title/author/date) · page row
          ──model heads (LightGBM exported to NumPy trees)──► probabilities
          ──decisions──► container → HMM-smoothed block posterior → cleanup → bodyText
                         title/author/date rankers + deterministic multilingual date parser
                         isArticle from the page head (or heuristic)
          ──► { isArticle, title, authors, publishedAt, bodyText, bodyConfidence, language, ... }
```

## Modules
| File | Role |
|---|---|
| `minixtract/html.py` | lenient parse (bytes/str, charset from meta), drop script/style/noscript/template/iframe, hidden detection, head metadata, JSON-LD parsing (`@graph` flattening, comment/trailing-comma repair) |
| `minixtract/blocks.py` | block segmentation; each block keeps owner element, tag (`#inline`, `#br` or tag), text, words, link words, images, heading level, context flags, class strings of ancestors |
| `minixtract/text.py` | digit folding (Arabic-Indic/Persian/full-width; ZWNJ preserved), whitespace cleaning, word counting (CJK aware), script counts, language detection, metric tokens (words or ja/zh bigrams) |
| `minixtract/dates/` | `common` (JDN, Jalali↔Gregorian, tabular Hijri), `en`, `fa` (Jalali/Hijri/Persian Gregorian month names, relative phrases), `ja` (eras, kanji numerals, 午前/午後, weekday suffix) |
| `minixtract/features.py` | block/container features + multilingual class/boilerplate regex flaggers |
| `minixtract/metadata.py` | candidate generation for title/author/date and their ranker features |
| `minixtract/model.py` | compact JSON model (`minixtract-trees/1`), NumPy vectorised tree inference, Platt scaling |
| `minixtract/extract.py` | orchestration: container+block heads → HMM smoothing → cleanup; heuristic fallback without a model |
| `training/` | crawler, silver/gold labels, feature datasets, LightGBM training + export, evaluation |

## Feature groups (block)
text stats · link density · script ratios (latin/arabic/han/kana) · tag one-hot · heading · section context
(article/main/nav/footer/aside/form/table/figure/li/button) · hidden · itemprop · class chrome flags (owner +
ancestors; en/fa/ja vocabulary) · content-class flags · parent/grandparent aggregates · sibling repeats ·
position (normalised, distance to h1 / first `<p>`) · neighbours ±1/±2 · windows ±3/±10 · duplicates ·
boilerplate vocabulary · metadata alignment (equals og:title / title / site name, start of description) ·
document stats · language/RTL.

Container: tag, class flags, section flags, size (blocks, words, images, headings, `<p>`, `<br>` blocks),
link density, longest block share, sentence-ending share, span/position, share of document, contains h1,
sibling repeats, text density.

## Decisions
- **Container**: argmax of the container head (ties → more words). Blocks outside get a −4 logit prior.
- **Blocks**: body head probability → logit → 2-state HMM forward–backward (stay 0.97 / 0.95) → posterior ≥ 0.5,
  then cleanup (hidden, equals title/site name, short boilerplate lines, trailing link bars).
- **Metadata**: candidate sets merged by normalised key; ranker heads pick the best; dates come from the parser
  (day precision preferred; Jalali converted to Gregorian; tabular Hijri flagged approximate).
- **isArticle**: page head ≥ 0.5, or the heuristic score (body words, paragraphs, JSON-LD/OG article signals, h1).

## Training
Labels: token overlap between block text and the reference body (≥0.65 positive, ≤0.2 negative, else ignored);
containers by F1 against the reference; candidates by key/date equality. Splits: GroupKFold by registrable
domain; Platt scaling on out-of-fold raw scores; the exported NumPy trees are checked to reproduce LightGBM
raw scores exactly (`export_max_abs_diff` in the model card).

## Performance note
Feature extraction is pure Python: ~130–550 ms per 200–500 KB page in the sandbox (reference: ~5 ms).
Optimisation candidates: cache class-flag regex results per element, vectorise window sums, skip containers
with a single block. Tracked in PLAN.md §6.

## Web UI (`minixtract/web/`)
`server.py` (stdlib `ThreadingHTTPServer`, 127.0.0.1 only) serves `index.html` — one self-contained page with inline
CSS/JS — and a JSON API: `GET /api/status`, `POST /api/extract` (html | html_b64 | url), `GET /api/examples/<lang>`,
`POST /api/job/{download,train,verify}` + `GET /api/job`. Jobs (`jobs.py`, `tasks.py`) run `do_download()` /
`do_train()` from `training/run_pipeline.py` in a thread and stream `print()` output into a log the page polls.
URL fetching caps responses at 5 MB / 20 s and refuses private addresses. Downloads go through
`training/cache.py` (sha256 manifest + gzip) so reruns only re-fetch files that fail verification.
