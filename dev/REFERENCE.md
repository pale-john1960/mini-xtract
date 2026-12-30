# Reference library — reverse-engineering notes (webxtract 0.0.7)

Source: https://github.com/taehnkim/webxtract (MIT). Site: https://webxtract.taekim.dev/.
Studied read-only; no code copied into this repo. These notes guide our design and our benchmark comparisons.

## Pipeline
1. **Pre-prune** with regexes: strip `script/style/nav/footer/noscript/form/aside/svg` subtrees (with exceptions), keep JSON-LD.
2. **SAX parse** (htmlparser2) into a light tree; inherited context flags (`inNav/inFooter/inAside/inHeader/inMain/inArticle/inForm/inCode`,
   `isHidden`, `isSrOnly`) and two regex-derived class-flag sets: *chrome* (comment, related, sidebar, promo, share, newsletter, social,
   recommend, breadcrumb, menu, modal, …) and *extraction* (author, byline, date, publish, title, entry-content, post-content, article-body).
3. **Blocks** ("rows"): headings/pre/figcaption/table emitted whole; leaf block elements with text; runs of inline children flushed as `#inline`.
   `<br><br>` inside prose flushes a paragraph; single `<br>` → `\n`.
4. **Features** per block (137 dims): structural flags, class regex stats on ancestors, sibling repeat stats, text stats
   (words, link words, punctuation, endings), one-hot tags, duplicates, neighbour features (±1, ±2), windowed unlinked words (w=3, w=10),
   parent/grandparent summaries (count, words, link ratio, prose ratio, longest, #p, first/last position), document stats, and a
   *section density* score (Σ over 5 ancestors of `(free²/words)/depth × (1 − linked/words)`).
   Container vector 53 dims; title/date candidate vector 48; author candidate vector 70; page-intent vector 14.
5. **Models**: sklearn `HistGradientBoostingClassifier`, 12–54 trees per head, ≤10 leaves, lr 0.16–0.35; heads: title, author, date,
   root (container), body-semantic, body-structure (distilled), complete, passage (boilerplate), intent. Body = argmax container, blocks ≥ 0.5.
   Export: preorder trees, uint8 feature idx, uint16 threshold (top float bits), fixed-point leaves (1/4096) → 99.8 KB gzip.
6. **Metadata**: candidates from `<title>`, `og:title`, `twitter:title`, JSON-LD (headline/name/author/datePublished), meta name keys,
   `<time datetime>`, microdata, visible byline/dateline blocks; GBDT rankers pick the best; authors kept at p ≥ 0.5.
7. **Dates**: epoch, ISO, `YYYY.MM.DD`, `DD.MM.YYYY`, month names for en/fr/de/es/uk/ru, `YYYY年M月D日`, `MM/DD/YYYY` (ambiguity heuristics),
   month-year fallback. **No Arabic-Indic digits, no Jalali/Hijri calendars, no Japanese eras, no kanji numerals.**
8. **isArticle**: page classifier (WCXB non-articles + synthetic) blended with prose recovery; threshold 0.5 (intent veto 0.047).
9. **Cleanup/render**: table → list/grid, images (lazy-src), embeds → links, footnotes, equations → LaTeX, code fences, headings demoted.

## Training data (mostly private)
2,630 articles / 998 publisher groups (RSS/Atom-derived silver labels, Article Extraction Benchmark, Mozilla, Goose, Trafilatura-labelled)
+ 281k blocks from public `williambrach/html-boilerplate-labeled` + synthetic fragments/augmenters (seed 104).
Silver body label: block positive if ≥ 0.65 of its tokens occur in the reference text (n-gram correction). GroupKFold by registrable domain.

## Benchmarks they publish (Dec 24 2026)
Scoring: tokens = NFKC → lower → `[\p{L}\p{N}]+`; CJK uses character bigrams; "pass" = F1 ≥ 0.90; authors exact set; date = calendar day.
- NewsXLM 2,080 pages / 384 sites / 56 langs: title 83.5, author 39.3, date 64.9, body 73.4, all-four 31.8 (Readability body 74.1, Trafilatura 73.0).
- **fa** (32 pages / 3 sites): title 90.6, author 86.4, date 75.0, **body 75.0** (Readability 96.9, Trafilatura 96.9, Defuddle 90.6).
- **ja** (32 pages / 2 sites): title 81.3, date 50.0, **body 25.0** (Readability 25.0, Trafilatura 37.5, Defuddle 0.0).
- WebMainBench en (453): 86.97 simple / 87.75 markdown; zh (674): 83.86 / 84.12.

## What we do differently
- Real DOM (lxml) → exact node alignment with NewsXLM xpaths, container features, CSS class regexes in en/fa/ja.
- LightGBM heads with more capacity; calibrated probabilities.
- HMM smoothing + gap bridging for body boundaries instead of a flat threshold.
- Deterministic multilingual date parser (Jalali, Hijri lunar, Japanese eras/kanji numerals, Arabic-Indic/full-width digits).
- Language-aware word counting and metrics; ZWNJ-safe Persian text handling.
- Public-data-only training pipeline (NewsXLM gold labels + WebMainBench eval + boilerplate corpus + optional CC-NEWS distant labels).
