"""One-command pipeline: crawl (optional) -> labels -> features -> train -> evaluate.

  python -m training.run_pipeline --config configs/smoke.yaml
  python -m training.run_pipeline --config configs/full.yaml --skip-crawl   # after NewsXLM download
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load as load_config
from .dataset import build
from .evaluate import evaluate, to_markdown
from .silver import label_index
from .train import main as train_main


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--skip-crawl", action="store_true")
    ap.add_argument("--skip-labels", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    raw = cfg["data"]["raw_dir"]
    labels = cfg["data"]["labels"]
    if not args.skip_crawl:
        from .feeds import crawl

        crawl(langs=cfg["crawl"]["langs"], out_dir=raw, per_feed=cfg["crawl"]["per_feed"], delay=cfg["crawl"]["delay"])
    if not args.skip_labels:
        label_index(raw)
    build(labels, raw, cfg["data"]["features_dir"])
    rc = train_main(["--config", args.config] if args.config else [])
    if rc:
        return rc
    if not args.skip_eval:
        df = evaluate(labels, raw, cfg["model_path"])
        md = to_markdown(df)
        print(md)
        Path("benchmarks").mkdir(exist_ok=True)
        Path("benchmarks/RESULTS.md").write_text("# mini-xtract results\n\n" + md + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
