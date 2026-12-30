# DEVLOG

Newest entries at the bottom. Each entry: date, what was done, decisions, commands that worked, next steps.

## Current state (keep authoritative)
- Phase: **P0 done → P1 starting** (see PLAN.md §5)
- Models: none yet
- Data: none downloaded yet (downloaders not written yet)
- Last commit: initial plan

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
