"""Background tasks for the web UI: download, train, verify, evaluate (test a model)."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def _cfg():
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from training.config import load

    return load(str(root / "configs" / "full.yaml"))


def make_task(kind: str, cache_dir: Path, jobs, params: dict | None = None):
    params = params or {}
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    def run(job):
        from . import settings as user_settings

        stopped = job.stop.is_set
        token = user_settings.hf_token(cache_dir)       # data/settings.json, else HF_TOKEN
        cfg = _cfg()
        cfg["data"]["raw_dir"] = str(cache_dir)
        cfg["data"]["labels"] = f"{cache_dir}/rss/labels.jsonl,{cache_dir}/newsxlm/labels.jsonl"
        cfg["data"]["features_dir"] = str(Path(cache_dir).parent / "features")
        cfg["model_path"] = str(root / "minixtract" / "models" / "model.json.gz")
        if kind == "download":
            from training.run_pipeline import do_download

            job.set_progress(0.01, "starting download")
            with jobs.redirect(job):
                do_download(cfg, log=job.log, progress=lambda f, l="": job.set_progress(f, l or "downloading"),
                            should_stop=stopped, token=token)
            if stopped():
                job.finish(stopped=True)
                return
            if isinstance(res, dict) and res.get("step_complete"):
                job.log("Step complete — click Download data again to continue where this step stopped.")
                job.set_progress(1.0, "step complete — download again to continue")
            else:
                job.set_progress(1.0, "data ready")
        elif kind == "evaluate":
            from training.evaluate import evaluate, to_markdown

            model_path, model_id = params["model"], params["id"]
            job.set_progress(0.02, f"testing {model_id}")
            job.log(f"testing {model_id} on the labelled pages ({cfg['data']['labels']}) …")
            with jobs.redirect(job):
                df = evaluate(cfg["data"]["labels"], cfg["data"]["raw_dir"], model_path, baselines=("heuristic",))
                md = to_markdown(df)
            rows = [ {k: (None if v != v else v) for k, v in r.items()} for r in df.to_dict("records")] if len(df) else []
            out_dir = Path(cache_dir).parent / "evaluations"
            out_dir.mkdir(parents=True, exist_ok=True)
            payload = {"id": model_id, "model": model_path, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       "rows": rows, "markdown": md}
            (out_dir / f"{model_id}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
            job.log(md if md != "_no results_" else "no labelled pages with a body to test on — download data first")
            job.set_progress(1.0, f"{model_id} tested")
        elif kind == "train":
            try:
                import lightgbm  # noqa: F401
            except ImportError:
                job.log('missing dependency: run  pip install -e ".[ml]"  and train again')
                raise RuntimeError("LightGBM is not installed")
            from training.run_pipeline import do_train

            job.set_progress(0.05, "building features")
            with jobs.redirect(job):
                out = do_train(cfg, log=job.log, holdout=0.34, should_stop=stopped)
            if stopped():
                job.finish(stopped=True)
                return
            job.set_progress(1.0, "model trained")
            job.log(f"model saved: {out['model']}")
        elif kind == "verify":
            from training.newsxlm import verify

            with jobs.redirect(job):
                verify(str(cache_dir), log=job.log)
            job.set_progress(1.0, "verified")
        else:
            raise ValueError(f"unknown job {kind}")

    return run
