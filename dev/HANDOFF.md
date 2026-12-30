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
- Library + training pipeline complete; heuristic is the default, smoke model proves the model path.
- **Blocked here, works on a normal machine:** Hugging Face downloads (HTTP 429 from the sandbox IP).
  Next task = `python -m training.newsxlm --langs en,fa,ja --max-per-lang 4000` then `configs/full.yaml`.
- See the top of `DEVLOG.md` ("Current state") — keep that section authoritative.

## Quick commands
```bash
python -m pytest -q                                                      # 55 tests
python -m minixtract examples/fa.html --pretty                           # CLI demo
python -m training.run_pipeline --config configs/smoke.yaml              # crawl + train + evaluate (~5 min)
python -m training.evaluate --labels data/raw/labels.jsonl --raw data/raw --model minixtract/models/smoke.json.gz
```
