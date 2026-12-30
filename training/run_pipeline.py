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
    ap.add_argument("--holdout", type=float, default=0.34,
                    help="fraction of sites held out for evaluation (0 = train on everything, evaluate in-sample)")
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
    # deterministic site-level holdout: every k-th site (sorted) is never used for training
    from .dataset import registrable

    hosts = sorted({registrable(json.loads(l).get("host") or "") for l in Path(labels).read_text(encoding="utf-8").splitlines() if l.strip()})
    holdout = []
    if args.holdout and len(hosts) >= 4:
        k = max(2, round(1 / args.holdout))
        holdout = hosts[::k]
    train_args = ["--config", args.config] if args.config else []
    if holdout:
        train_args += ["--exclude-groups", ",".join(holdout)]
    rc = train_main(train_args)
    if rc:
        return rc
    if not args.skip_eval:
        sections = []
        if holdout:
            df = evaluate(labels, raw, cfg["model_path"], hosts=holdout, by_host=True)
            sections.append("## Held-out sites (never seen in training): " + ", ".join(holdout) + "\n\n" + to_markdown(df))
        df_all = evaluate(labels, raw, cfg["model_path"])
        sections.append("## All labelled pages (in-sample for the training sites)\n\n" + to_markdown(df_all))
        md = "\n\n".join(sections)
        print(md)
        Path("benchmarks").mkdir(exist_ok=True)
        Path("benchmarks/RESULTS.md").write_text("# mini-xtract results\n\n" + md + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
