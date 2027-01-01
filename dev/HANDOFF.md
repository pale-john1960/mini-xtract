# HANDOFF — start here if you are a new session

**Project**: mini-xtract — HTML article extraction (title / authors / date / body) for English, Persian, Japanese,
using block-level features + gradient-boosted trees. Goal: beat https://webxtract.taekim.dev/ on en/fa/ja.
Repo: `git@github.com:pale-john1960/mini-xtract.git` (push over SSH; see `tools/setup_ssh.sh`).

## Reading order
0. `docs/HOW_IT_WORKS.md` — user-facing guide (plain-language part + technical part)
1. `dev/PLAN.md` — goals, decisions, phases with status checkboxes
2. `dev/DEVLOG.md` — what each session did (newest last), incl. exact commands that worked
3. `dev/ARCHITECTURE.md` — pipeline, features, model format
4. `dev/DATA.md` — datasets, licences, download commands, label derivation
5. `dev/BENCHMARKS.md` — scoring method, reference numbers, our numbers
6. `dev/REFERENCE.md` — reverse-engineering notes on the reference library

## Working rules (from the user)
- **Commit + push frequently** (small commits, clear messages) — the sandbox VM can be lost at any time.
- Plan before research/development; keep `PLAN.md` updated ("add as you go").
- Do **not** train the full model in-session; prove the pipeline with a small smoke run, make full training a
  one-command job for the user.
- Only public online datasets. Keep `upload/` read-only. Never commit keys or raw datasets.
- Keep docs in `dev/` current so a new session can continue without re-deriving anything.

## Environment notes (sandbox)
- No `ssh` binary / no sudo: use `tools/git_ssh.py` (Paramiko) via `tools/setup_ssh.sh`.
- Python 3.12 venv has: numpy, scipy, pandas, scikit-learn, lightgbm, xgboost, lxml, bs4, requests, regex, pytz,
  pyarrow, duckdb, paramiko, huggingface_hub. Node 24 available (used to run the reference as a baseline).
- Hugging Face file downloads may be rate-limited (HTTP 429) from the sandbox IP; use resumable downloads with backoff.

## Current state (2026-12-31)
- Everything for the user flow exists: `pip install -e ".[ml,data,baselines]"` → `python -m minixtract.web` →
  **Download data** → **Train model** → extract in the UI (or `python -m minixtract.web --train`).
- Data lives in `data/cache/` (git-ignored) and is verified by sha256; reruns never re-download intact files.
  The optional Hugging Face token lives in `data/settings.json` (set from the Data card).
- NewsXLM download uses `HttpRangeFile`: one metered resolver request per shard, all other range reads straight to
  storage; 429 waits the reported reset time; 600 MB per click is a step (click again to continue); row groups are
  skipped from footer statistics, 4 shards in parallel, no early stop (the dataset is sorted by language blocks —
  Persian is around shard 75–78). See `dev/DATA.md`.
- **Test** button per trained model runs the evaluation job; results live in `data/evaluations/<id>.json`.
  Each model has a Download button (`/api/models/<id>/file`).
- Benchmark gold data (Scrapinghub, WCXB, WebMainBench 545) is imported by the download step
  (`training/benchmarks.py`, archives in `data/downloads/`). The real HF download path was verified on 2027-01-01
  (fa/ja pages in shards 73–79).
- Models: `minixtract/models/model.json.gz` (latest) + `model-YYYYMMDD-HHMMSS.json.gz` per run, selectable in the
  UI (`minixtract/web/models.py`; ids resolve only inside the models directory).
- **Not exercisable from the sandbox:** a successful HF shard read (the sandbox IP is rate-limited). The reader is
  covered by `tests/test_download_http.py` (local range server) and was sanity-checked against GitHub raw. If the
  download fails on a user machine, read the console: every request is logged with its status.
- See the top of `DEVLOG.md` ("Current state") — keep that section authoritative.

## Quick commands
```bash
python -m pytest -q                                    # 95 tests (~15 s; MINIXTRACT_RETRY_SCALE=0 makes retry sleeps instant)
python -m minixtract.web                               # UI on http://127.0.0.1:8765
python -m minixtract.web --train                       # headless download + train + serve
python -m training.newsxlm --verify                    # re-hash the cache, refetch broken pages
python -m training.evaluate --labels data/cache/newsxlm/labels.jsonl --raw data/cache --model minixtract/models/model.json.gz
```
