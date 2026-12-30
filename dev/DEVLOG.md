# DEVLOG

Newest entries at the bottom. Each entry: date, what was done, decisions, commands that worked, next steps.

## Current state (keep authoritative)
- Phase: **P0–P3 + P5 + P6 done; P4 smoke done, full training pending (user-run)** — see PLAN.md §5
- Models: heuristic default; `minixtract/models/smoke.json.gz` (91 KB, 104 RSS pages) — not a quality model
- Data: `data/raw` (112 RSS pages, not committed); NewsXLM loader ready but untested here (HF 429)
- Web UI: `python -m minixtract.web` → Download data → Train → extract (61 tests passing)
- Data cache: `data/cache/` (sha256 manifest; verify + refetch only broken pages; NewsXLM ≤ 400 pages/lang, ≤ 600 MB)
- Next: run Download + Train on the user's machine (HF downloads were blocked from the sandbox IP)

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
