"""YAML config for training runs."""
from __future__ import annotations

from pathlib import Path

import yaml

DEFAULTS = {
    "data": {"raw_dir": "data/raw", "labels": "data/raw/labels.jsonl", "features_dir": "data/features"},
    "crawl": {"per_feed": 12, "delay": 1.0, "langs": ["en", "fa", "ja"]},
    "train": {
        "n_folds": 5,
        "seed": 42,
        "params": {"learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20, "feature_fraction": 0.8,
                   "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0, "verbosity": -1},
        "n_estimators": 600,
        "early_stopping": 50,
        "heads": ["body", "container", "title", "author", "date", "page"],
    },
    "model_path": "minixtract/models/model.json.gz",
    "newsxlm": {"enabled": False, "repo": "ispras-crawlers/newsxlm", "langs": ["en", "fa", "ja"], "max_per_lang": None,
                "out": "data/newsxlm"},
}


def load(path: str | None) -> dict:
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    cfg["train"]["params"] = dict(DEFAULTS["train"]["params"])
    if path and Path(path).exists():
        user = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                for kk, vv in v.items():
                    if isinstance(vv, dict) and isinstance(cfg[k].get(kk), dict):
                        cfg[k][kk] = {**cfg[k][kk], **vv}
                    else:
                        cfg[k][kk] = vv
            else:
                cfg[k] = v
    return cfg
