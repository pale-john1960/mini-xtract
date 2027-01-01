"""Pipeline steps shared by the CLI and the web UI.

  do_download(cfg, log)          NewsXLM subset (cached, budgeted) + RSS pages + silver labels
  do_train(cfg, log, holdout)    features -> LightGBM heads -> model.json.gz -> evaluation
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load as load_config
from .dataset import build, registrable
from .evaluate import evaluate, to_markdown
from .silver import label_index


def do_download(cfg: dict, log=print, rss: bool = True, progress=None, should_stop=None, token: str | None = None) -> dict:
    """NewsXLM → benchmark datasets → RSS pages. Each step is independent: if one fails, the error is logged,
    the others still run, and the result lists the warnings (nothing already saved is lost)."""
    sys_path = Path(__file__).resolve().parents[1]
    import sys

    if str(sys_path) not in sys.path:
        sys.path.insert(0, str(sys_path))
    from . import newsxlm

    cache = cfg["data"]["raw_dir"]
    res = {"warnings": []}

    def step(name: str, fn):
        if should_stop and should_stop():
            log(f"stopped by user — {name} skipped (click Download data again to continue)")
            return None
        try:
            return fn()
        except KeyboardInterrupt:
            raise
        except Exception as e:  # noqa: BLE001
            msg = f"{name} failed: {type(e).__name__}: {str(e)[:200]}"
            log(msg + " — continuing with the other steps; rerun the download to retry this one")
            res["warnings"].append(msg)
            return None

    if cfg["newsxlm"].get("max_per_lang", 0) > 0:
        def newsxlm_step():
            log("verifying cached NewsXLM pages …")
            newsxlm.verify(cache, log=log)
            return newsxlm.download(langs=tuple(cfg["crawl"]["langs"]), max_per_lang=cfg["newsxlm"]["max_per_lang"],
                                    max_mb=cfg["newsxlm"]["max_mb"], cache_dir=cache,
                                    delay=cfg["newsxlm"].get("delay", 1.0), log=log, should_stop=should_stop,
                                    progress=progress, token=token)

        out = step("NewsXLM download", newsxlm_step)
        if out:
            res.update(out)
    bench = cfg.get("benchmarks") or {}
    if bench.get("sources"):
        def bench_step():
            from .benchmarks import run as run_bench

            log("importing public gold benchmark datasets (Scrapinghub, WCXB, WebMainBench) …")
            return {"benchmarks": run_bench(cache, log=log, progress=progress, should_stop=should_stop, token=token,
                                            sources=tuple(bench["sources"]), webmainbench=str(bench.get("webmainbench", "545")))}

        res.update(step("benchmark datasets", bench_step) or {})
    if rss:
        def crawl_step():
            from .feeds import crawl

            log("crawling RSS feeds for extra pages …")
            return crawl(langs=cfg["crawl"]["langs"], out_dir=cache, per_feed=cfg["crawl"]["per_feed"],
                         delay=cfg["crawl"]["delay"], log=log, should_stop=should_stop)

        step("RSS crawl", crawl_step)

        def reference_step():
            from .feeds import crawl_reference

            log("fetching the reference project's article list (encyclopaedia and documentation pages) …")
            return crawl_reference(cache, log=log, should_stop=should_stop)

        step("reference URL list", reference_step)

        def label_step():
            from .silver import label_index

            log("labelling RSS pages …")
            return label_index(cache, log=log, progress=progress, should_stop=should_stop)

        step("RSS labelling", label_step)
    if res["warnings"]:
        log(f"download finished with {len(res['warnings'])} warning(s): " + " | ".join(w.split(": ", 1)[0] + " failed" for w in res["warnings"]))
    return res


def do_train(cfg: dict, log=print, holdout: float = 0.0, evaluate_after: bool = True, should_stop=None, progress=None) -> dict:
    sys_path = Path(__file__).resolve().parents[1]
    import sys

    if str(sys_path) not in sys.path:
        sys.path.insert(0, str(sys_path))
    from .train import main as train_main

    labels, raw = cfg["data"]["labels"], cfg["data"]["raw_dir"]
    bench_labels = Path(raw) / "bench" / "labels.jsonl"
    if bench_labels.exists() and str(bench_labels) not in str(labels).split(","):
        labels = f"{labels},{bench_labels}"
    log(f"building feature rows from {labels} …")
    counts = build(labels, raw, cfg["data"]["features_dir"], progress=progress, log=log)
    if not counts.get("block"):
        raise RuntimeError("no labelled pages yet — run the download first")
    hosts = sorted({registrable(json.loads(l).get("host") or "") for lp in str(labels).split(",") if Path(lp).exists()
                    for l in Path(lp).read_text(encoding="utf-8").split("\n") if l.strip()})
    hold = []
    if holdout and len(hosts) >= 4:
        k = max(2, round(1 / holdout))
        hold = hosts[::k]
    args = ["--data", cfg["data"]["features_dir"], "--out", cfg["model_path"]]
    if hold:
        args += ["--exclude-groups", ",".join(hold)]
        log(f"holdout sites: {', '.join(hold)}")
    log("training LightGBM heads (progress is printed per head; a head can take a few minutes) …")
    rc = train_main(args, should_stop=should_stop, progress=progress)
    if rc:
        raise RuntimeError("training failed (see log)")
    out = {"model": cfg["model_path"], "holdout": hold, "rows": counts}
    if evaluate_after and not (should_stop and should_stop()):
        log("evaluating the new model on the labelled pages …")
        sections = []
        if hold:
            df = evaluate(labels, raw, cfg["model_path"], hosts=hold, progress=progress, log=log)
            sections.append("## Held-out sites (never seen in training): " + ", ".join(hold) + "\n\n" + to_markdown(df))
        df_all = evaluate(labels, raw, cfg["model_path"], progress=progress, log=log)
        sections.append("## All labelled pages\n\n" + to_markdown(df_all))
        md = "\n\n".join(sections)
        Path("benchmarks").mkdir(exist_ok=True)
        Path("benchmarks/RESULTS.md").write_text("# mini-xtract results\n\n" + md + "\n", encoding="utf-8")
        log(md)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--skip-crawl", action="store_true", help="download NewsXLM only (no RSS crawl)")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--holdout", type=float, default=0.34)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if not args.skip_download:
        do_download(cfg, rss=not args.skip_crawl)
    do_train(cfg, holdout=args.holdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
