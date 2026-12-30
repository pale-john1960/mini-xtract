# HANDOFF — start here if you are a new session

**Project**: mini-xtract — HTML article extraction (title / authors / date / body) for English, Persian, Japanese,
using block-level features + gradient-boosted trees. Goal: beat https://webxtract.taekim.dev/ on en/fa/ja.
Repo: `git@github.com:pale-john1960/mini-xtract.git` (push over SSH; see `tools/setup_ssh.sh`).

## Reading order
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

## Current state (2026-12-30)
- Everything for the user flow exists: `pip install -e ".[ml,data,baselines]"` → `python -m minixtract.web` →
  **Download data** → **Train model** → extract in the UI (or `python -m minixtract.web --train`).
- Data lives in `data/cache/` (git-ignored) and is verified by sha256; reruns never re-download intact files.
- **Not exercised from the sandbox:** the real Hugging Face download (HTTP 429 from the sandbox IP). The loader is
  unit-tested against a synthetic parquet shard with the real schema. If it fails on a user machine, start with
  `python -m training.newsxlm --verify` and read `data/jobs/*.log`.
- See the top of `DEVLOG.md` ("Current state") — keep that section authoritative.

## Quick commands
```bash
python -m pytest -q                                    # 61 tests
python -m minixtract.web                               # UI on http://127.0.0.1:8765
python -m minixtract.web --train                       # headless download + train + serve
python -m training.newsxlm --verify                    # re-hash the cache, refetch broken pages
python -m training.evaluate --labels data/cache/newsxlm/labels.jsonl --raw data/cache --model minixtract/models/model.json.gz
```
