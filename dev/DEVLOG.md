# DEVLOG

Newest entries at the bottom. Each entry: date, what was done, decisions, commands that worked, next steps.

## Current state (keep authoritative)
- Phase: **P0–P3 + P5 + P6 + P7 done; P4 smoke done, full training pending (user-run)** — see PLAN.md §5
- Models: heuristic default until trained; `minixtract/models/smoke.json.gz` (demo). Each training run writes
  `model.json.gz` (latest) + `model-YYYYMMDD-HHMMSS.json.gz`; the UI's Model menu lists them all (`web/models.py`)
- Data: `data/cache/` (sha256 manifest; verify + refetch only broken pages; NewsXLM ≤ 400 pages/lang, ≤ 600 MB data)
- NewsXLM download: `HttpRangeFile` resolves the signed storage link once per shard (1 metered request per shard),
  waits the exact `RateLimit` reset time on 429, never records "missing"; 600 MB is a *step* (click again to continue);
  optional HF token in the Data card (`data/settings.json`); **the dataset is sorted by language blocks**
  (Persian ≈ rows 13,200–13,700 → shards ~75–78), so the loader reads every shard, skips row groups from the footer
  statistics and reads 4 shards in parallel; it never stops early on empty shards
- Jobs: a "stopping" job blocks new jobs (Train could start while the download thread was still crawling RSS);
  Train/Test logs: feature-building progress, per-head start line, no LightGBM deprecation spam, table output
  without `tabulate`; Test reports held-out sites (never trained on) separately from all pages
- Model testing: **Test** button per trained model → evaluate job → results in the Model panel and Report
  (`data/evaluations/<id>.json`)
- Benchmark datasets from the user's reference project are imported as extra gold training data
  (`training/benchmarks.py`: Scrapinghub 181, WCXB 1,842, WebMainBench 545 pages; archives kept in `data/downloads/`)
- Web UI: `python -m minixtract.web` → Download data → Train → Test → extract (95 tests passing, ~15 s)
- User guide: `docs/HOW_IT_WORKS.md` (Part 1 plain language, Part 2 technical), linked from the README
- **Verified on the real Hugging Face files (2027-01-01):** resolve → 302 → storage, footer-statistics skipping,
  and shards 73–79 yield 146 fa + 96 ja gold pages in 5 s / 7.9 MB
- Not exercisable from the sandbox: a successful HF shard read (sandbox IP is rate-limited) — the range reader is
  verified against a local range server (incl. 429/401/416) and against GitHub raw (redirects + 206)

---

## 2026-12-30 — Session 1 (kick-off, by Z CLI)

### Recon
- Read the reference site (https://webxtract.taekim.dev/) and cloned its source (MIT, `taehnkim/webxtract`, npm 0.0.7).
- Reverse-engineered the reference design (summarised in `REFERENCE.md`): ~137 block features, tiny sklearn
  HistGradientBoosting heads, flat 0.5 threshold, **no Persian/RTL support and weak Japanese results**
  (NewsXLM body pass-rate: fa 75 %, ja 25 %).
- Found public data: NewsXLM (HF `ispras-crawlers/newsxlm`, 29,081 pages / 56 langs, manual xpath labels),
  WebMainBench (Apache-2.0, en + ja), `williambrach/html-boilerplate-labeled`.

### Setup
- Installed the user's SSH key at `~/.ssh/id_rsa_mini_xtract` (never committed), verified GitHub's host key
  fingerprint (Ed25519 `SHA256:+DiY3wvvV6TuJJhbpZisF/zLDA0zPMSvHdkr4UvCOqU`) before trusting it.
- Sandbox has no `ssh` binary → wrote `tools/git_ssh.py` (Paramiko shim), `git config --global core.sshCommand`.
- Cloned the empty repo, branch `master`.

### Decisions
- Python package `minixtract`; lxml DOM; LightGBM heads; NumPy fallback inference; HMM smoothing for body blocks;
  deterministic multilingual date parsing (Jalali, Japanese eras, Arabic-Indic digits).
- Smoke-train only in-session; full training is a user-run command.

### Gotchas hit
- GitHub REST API rate-limited (403) from sandbox; HF website/`resolve` endpoints 429 intermittently;
  the HF datasets-server `/filter` cannot fully index the 48 GB NewsXLM (stays `partial`). → Read parquet shards
  directly with column projection + language filter (same approach the reference used: shards 6/55/94/130/158).
- Paramiko shim: never block on `stdin.read()` — only read stdin when `select` reports it readable.

### Next
P1 core library → P2 multilingual → P3 data → P4 smoke training → P5 evaluation → P6 docs.

### Session 1 (continued) — build
- Built the library (P1/P2), training pipeline (P3/P4), evaluation (P5) and docs (P6); see PLAN.md for the checklist.
- Smoke run: 112 RSS pages crawled (BBC/Theguardian/NPR, IRNA/ISNA/Mehr/Tabnak/Khabaronline, ITmedia/GIGAZINE),
  104 labelled; features 14.8k block rows; all heads trained; export verified exact (`export_max_abs_diff = 0`).
- Held-out evaluation is dominated by the weak-supervision labels (bodies come from trafilatura/readability
  agreement or JSON-LD articleBody), so the "model vs trafilatura" comparison on this corpus is **not** a fair
  quality claim; the model was also trained on only ~70 pages. Treat `benchmarks/RESULTS.md` as a pipeline check.
- Fixes worth remembering: JS-style truncating division for the jalaali formulas; `<br><br>` paragraph splitting;
  `splitlines()` breaks JSONL on U+2028 (use `split("\n")` + escape); heuristic baseline must pass `model=False`;
  SSH shim needs a sender thread (blocking sends) or larger pushes fail with early EOF.
- Performance: 130–550 ms per 200–500 KB page (pure-Python features) vs ~5 ms for the reference — optimisation pending.

### Session 1 (continued) — web UI + "straight to work" flow
- `minixtract/web/`: stdlib HTTP server (127.0.0.1), JSON API, background jobs with log + progress; single-file UI
  (dark/light, RTL/CJK fonts, Article·Markdown·JSON·Blocks tabs, Model & data panel with live console).
- `training/cache.py` + rewritten `training/newsxlm.py`: per-page cached files, labels written during download,
  shard state, per-language caps and a traffic budget; `verify()` drops only broken entries. RSS pages cached too.
- `training/run_pipeline.py` refactored into `do_download()` / `do_train()` used by both CLI and UI.
- Verified: 61 tests (cache caps/resume/refetch on a synthetic parquet shard; API smoke tests), Playwright
  screenshots in dark/light/mobile with no JS errors. The real HF download still could not be exercised here.
- Gotchas: a backgrounded `&` server dies when the tool call ends (use run_in_background); markdown table
  separator rows can start with `|:`; `splitlines()` vs `split("\n")` for JSONL.

## 2026-12-31 — Session 2: download root cause, model selection, HF token
### Root cause of "download still not working"
- Reproduced the user's `0031.parquet: missing (FileNotFoundError: <url>) — skipping` against the live endpoint:
  Hugging Face answers **HTTP 429** (anonymous rate limit per IP). `fsspec` 2026.3.0 wraps that error as
  `FileNotFoundError` (its own error path raises `AttributeError: 'NoneType' object has no attribute 'copy'`), and
  `_classify` trusted the exception name → the shard was recorded as permanently missing.
- Also found while testing the replacement: `requests` sends `Accept-Encoding: gzip`; a server may then answer a
  range request with `Content-Encoding: gzip`, so the bytes received are **not** the file bytes at those offsets
  (1-byte probe → 0 bytes). Range requests must use `Accept-Encoding: identity`.
### Fixes (`training/newsxlm.py`)
- `HttpRangeFile(io.RawIOBase)`: seekable file over HTTP range requests; one log line per request with the real
  status (`GET 0031.parquet [bytes=0-0] -> 206 1 B via <host> (1 redirect)`), 429/5xx retried with backoff
  (10→90 s, honours `Retry-After`), `HttpError(status)` for everything else, stop-aware sleeps, bytes counter.
- `_classify`: a real status anywhere in the exception chain (`__cause__` **and** `__context__`) decides; only 404 is
  "missing"; 401/403 stop the run once (bad token / blocked network is not per-shard); 499 = stopped by user.
- Download loop: rate-limited shards are retried, never skipped; after two consecutive rate-limited shards the run
  stops with an actionable message; the fail-fast ("same error repeats") applies only to unclassified errors and
  streaks reset on any successful read; `failed_shards` entries are removed when a shard later succeeds; old
  `missing_shards` verdicts are dropped from `state.json` and those shards are read again.
- `MINIXTRACT_RETRY_SCALE` is now actually honoured (tests: 0) — the suite went from 65–85 s to ~12 s.
### Features
- Hugging Face token field in the Data card → `data/settings.json` (0600, masked in the UI, never logged in full).
- Model registry (`minixtract/web/models.py`): every `minixtract/models/*.json.gz` is selectable by id; trainer
  keeps a timestamped copy per run; `/api/status.models` lists them with created/size/body F1; `/api/extract`
  `model` accepts an id (validated, resolves only inside the models dir); timestamped copies can be deleted.
- UI: Model menu built from the registry, "Saved to" path now actually shown (it was overwritten before),
  budget wording fixed ("600 MB = total dataset data used for training").
### Verification
- 84 tests: range reader vs a local range server (exact bytes, 429-then-206, 401, 416), shard over HTTP == local,
  masked-429 chain → "rate", persistent 429 → no permanent skip, stop during a rate-limit wait, registry/settings
  guard rails; Playwright: selector lists models, Persian example runs through a chosen copy, no JS errors.
- Real training run in the sandbox (47 RSS pages) produced `model.json.gz` + versioned copy + metrics in meta.
### Gotchas
- `Path("x.json.gz").stem` is `x.json` — derive model ids and card names from the filename instead.
- Background server for UI checks: `python -m minixtract.web --port N --no-browser` (no `--quiet` flag).

## 2026-12-31 — Session 3: fewer metered requests, step-wise download, model testing
### Facts established (why the download kept failing for the user)
- HF rate limits apply to **resolver** URLs (`/resolve/…`) per IP (anonymous) / per account (token) in 5-minute
  windows; storage/CDN reads are not in that bucket. A 429 carries a `RateLimit` header with the reset time (no
  `Retry-After`). Source: https://huggingface.co/docs/hub/en/rate-limits
- The previous reader followed the redirect on *every* range read → 10–17 metered requests per shard.
- The datasets-server `/filter`, `/search` (503 "index loading") and `/rows?columns=language` (422 scan limit) cannot
  replace the shard scan; `/rows` without filtering would transfer far too much.
- A browser User-Agent changes nothing against HF (429 identical with a Chrome UA); the limit is per IP.
### Changes
- `HttpRangeFile`: first request per shard resolves the signed storage link (302 → cached until it expires, parsed from
  `X-Amz-Expires`/`Expires`; 403 → resolve again); all further range reads go straight to storage and carry no token.
  The size probe is one suffix-range request (`bytes=-65536`) that also fetches the parquet footer.
  429 waits honour the `RateLimit` `t=` reset time. Browser-like headers by default (`MINIXTRACT_UA` overrides).
- `download()`: `max_mb` is now a per-run **step** ("step complete — click Download data again to continue") instead of
  a permanent stop; result carries `step_complete` / `more_shards`; the UI toasts and keeps the job label.
- RSS crawler uses the same browser-like headers (news sites do block unknown bots).
- Evaluate job (`POST /api/job/evaluate {model}`) + **Test** buttons in the Model panel; results per model in
  `data/evaluations/<id>.json`, shown in the Model panel (pages, body F1, title/author/date accuracy averaged over
  languages) and as the first section of the Report, next to the no-model heuristic for comparison.
- Job consoles no longer capture the server's HTTP access log (it wrote to the redirected stderr).
### Verification
- 88 tests: resolver used once per shard, token sent to the resolver only, expired link re-resolved, `RateLimit`
  wait, shard over redirect == local, step budget resumes, evaluate job API; Playwright: Test → result row + Report.
- Still not exercisable from the sandbox: a successful HF read (this IP is rate-limited at the CDN edge).

## 2026-12-31 — Session 4: the real download log from the user's machine
### What the user's log showed
- The HTTP path works: `resolve -> 302 -> us.aws.cdn.hf.co`, `206` for every range, 1 metered + 7 storage requests
  per shard, no 429. But after 71 shards: `pages {'en': 400, 'fa': 0, 'ja': 0}` and "no wanted-language rows in the
  last 40 shards — stopping early". The 33 % was 400/1,200 pages.
- Cause: NewsXLM is **sorted by language blocks** (sampled via datasets-server `/rows`: bg 0–100, en 200–10,300,
  ru 10,400–13,200, fa ≈ 13,500, ar 13,700–15,700, es, fr, pt, …). The early stop ended at shard 70, just before the
  Persian block. Removed the early stop (`stall_limit` default 0).
- The Train log contained RSS crawl / "labelled N/134 pages" lines: `JobManager.running()` ignored "stopping", so
  Train started while the download thread was still crawling, and the global stdout redirect mixed the outputs.
- Training finished and saved the model; the job then crashed in `to_markdown` (`tabulate` missing) → the user
  reasonably wondered whether the model was complete. It was; the crash was in the report step.
### Changes
- Downloader: row groups are ruled out from the parquet footer statistics (language min/max) without a request;
  4 shards read in parallel (pages stored in shard order); progress = 70 % shards scanned + 30 % pages; no early stop.
- Jobs: "stopping" blocks new jobs; RSS crawl and labelling honour Stop.
- Training: progress lines while building features, "[head] training on N labelled rows (P positive) from S sites,
  F features, K-fold by site …", LightGBM `eval_X/eval_y` when supported (no deprecation spam), `to_markdown`
  fallback without `tabulate` (+ `tabulate` in the ml extras), holdout sites stored in the model (`excluded_groups`).
- Test (evaluate job): scores the model on the held-out sites first ("never used to train this model"), then on all
  pages, and labels both; the Model panel shows the held-out numbers when available.
### Not verified here
- A real HF read (sandbox IP is rate-limited). The footer-statistics path is unit-tested on a synthetic shard.
- Where the Japanese rows are (sampling at step 100 was rate-limited after row 13,300); the full scan finds them.

## 2027-01-01 — Session 5: benchmark datasets, model download, two bugs
### Bugs from the user's log
- `NameError: name 'res' is not defined` at the end of the download job: the step-complete check read a variable
  that was never assigned (the download itself had finished). Fixed.
- A model deleted outside the UI stayed in the dropdown: the list only refreshed on job events. The page now
  refreshes when it regains focus / every 60 s, and extraction with a missing model says so and falls back to Auto.
### Features
- `training/benchmarks.py`: the three public gold datasets the user's reference project used (Scrapinghub
  article-extraction-benchmark, WCXB, WebMainBench 545) are imported as training data: resumable one-time archive
  downloads in `data/downloads/`, pages in the verified cache, labels in `bench/labels.jsonl`. Real run here:
  181 + 1,842 + 545 pages (en 2,017 / zh 69 / ja 10 / other 7), ~220 MB of archives.
- Model download: `GET /api/models/<id>/file` (installed ids only) + a Download button per model.
### Verified against Hugging Face (the sandbox IP was not rate-limited this time)
- `resolve 0031.parquet -> 302 -> us.aws.cdn.hf.co`, tail read `206`, `6/6 row group(s) ruled out by the footer
  statistics`, 2 requests / 0.07 MB for an empty shard; shards 73–79 → 146 fa + 96 ja gold pages with
  title/date/body in 5 s / 7.9 MB. This is the first real-HF validation of the whole download path.

## 2027-01-01 — Session 6: Windows file-lock crash, graceful downloads, user guide
### Bug from the user's log (Windows)
- `PermissionError: [WinError 5] Access is denied: manifest.tmp -> manifest.json` during the benchmark import:
  Windows refuses `os.replace` while another thread has the destination open — the UI's status poll constructs a
  `Cache` and reads `manifest.json` every poll, racing the job thread's save.
- Fix: `Cache.shared(root)` — one instance per directory, one lock, so jobs and status polls share one in-memory
  manifest; `replace_with_retry()` retries the replace for up to ~3 s and otherwise writes the file in place
  (writing is allowed while a reader holds the file; replacing is not); same for page files, archive moves and
  unlink. Test simulates the sharing violation.
### Graceful downloads
- `do_download` runs NewsXLM → benchmarks → RSS crawl → reference URL list → labelling as independent steps; a
  failing step is logged and listed in `warnings`, the others finish, the job ends "data ready · N step(s) failed".
- The reference project's 41-URL article list (encyclopaedia/docs pages in en/fa/ja) is fetched once and labelled
  with the silver step; its synthetic page generator was not ported (a stopgap by its own description).
### Documentation
- `docs/HOW_IT_WORKS.md`: Part 1 for non-technical readers (what it does, the five steps, where the data comes
  from, how it learns, what Test means, what the buttons mean, what to do when something goes wrong); Part 2
  technical (pipeline, blocks, features, heads and decisions, metadata, multilingual layer, data and labelling,
  training, evaluation, downloader internals, model files and API, layout).

