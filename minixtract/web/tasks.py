"""Background tasks for the web UI: download, train, verify."""
from __future__ import annotations

import sys
from pathlib import Path


def _cfg():
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from training.config import load

    return load(str(root / "configs" / "full.yaml"))


def make_task(kind: str, cache_dir: Path, jobs):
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
            job.set_progress(1.0, "data ready")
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
