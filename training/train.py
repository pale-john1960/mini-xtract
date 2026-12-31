"""Train the LightGBM heads, calibrate them, export minixtract/models/model.json.gz and write a model card.

Usage:
  python -m training.train --config configs/smoke.yaml
  python -m training.train --config configs/full.yaml --holdout 0.2
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from minixtract.model import Head, export_booster, save_model
from .config import load as load_config
from .dataset import load_rows

META_COLS = {"page_id", "group", "lang", "label", "weight", "idx", "words", "n_idx", "cand_key", "has_body_label"}


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META_COLS]


def _fit_one(Xtr, ytr, wtr, Xva, yva, wva, params, n_estimators, early_stopping, seed):
    import lightgbm as lgb

    p = dict(params)
    p.update({"objective": "binary", "seed": seed, "n_estimators": n_estimators, "verbose": -1})
    model = lgb.LGBMClassifier(**p)
    callbacks = []
    callbacks = [lgb.early_stopping(early_stopping, verbose=False)] if (Xva is not None and len(np.unique(yva)) > 1) else []
    fit_kw = {}
    if callbacks:
        import inspect

        if "eval_X" in inspect.signature(model.fit).parameters:       # LightGBM >= 4.6 API (no deprecation warnings)
            fit_kw = {"eval_X": [Xva], "eval_y": [yva], "eval_sample_weight": [wva]}
        else:
            fit_kw = {"eval_set": [(Xva, yva)], "eval_sample_weight": [wva]}
    model.fit(Xtr, ytr, sample_weight=wtr, callbacks=callbacks, **fit_kw)
    best = getattr(model, "best_iteration_", 0) or n_estimators
    return model, best


def train_head(df: pd.DataFrame, head: str, cfg: dict, seed: int = 42) -> tuple[Head, dict]:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, roc_auc_score
    from sklearn.model_selection import GroupKFold

    df = df[df["label"] >= 0].copy()
    feats = feature_columns(df)
    X, y, w, g = df[feats], df["label"].astype(int).to_numpy(), (df["weight"] if "weight" in df.columns else pd.Series(1.0, index=df.index)).fillna(1.0).to_numpy(), df["group"].astype(str).to_numpy()
    groups = np.unique(g)
    n_folds = int(cfg["n_folds"])
    n_splits = max(2, min(n_folds, len(groups)))
    metrics: dict = {"n_rows": int(len(df)), "n_pos": int(y.sum()), "n_groups": int(len(groups)), "n_features": len(feats)}
    oof = np.zeros(len(df))
    best_iters = []
    skf = GroupKFold(n_splits=n_splits)
    for k, (tr, va) in enumerate(skf.split(X, y, g)):
        if len(np.unique(y[va])) < 2 or len(np.unique(y[tr])) < 2:
            continue
        model, best = _fit_one(X.iloc[tr], y[tr], w[tr], X.iloc[va], y[va], w[va], cfg["params"], cfg["n_estimators"],
                               cfg["early_stopping"], seed + k)
        oof[va] = np.asarray(model.predict(X.iloc[va], raw_score=True)).ravel()
        best_iters.append(best)
    # metrics on OOF (raw scores -> logistic with default 1,0 is fine for ranking metrics)
    if len(np.unique(y)) >= 2 and (oof != 0).any():
        m = oof != 0
        metrics["oof_auc"] = float(roc_auc_score(y[m], oof[m]))
        metrics["oof_ap"] = float(average_precision_score(y[m], oof[m]))
        pred = (1 / (1 + np.exp(-oof[m]))) >= 0.5
        tp = float(((pred == 1) & (y[m] == 1)).sum()); fp = float(((pred == 1) & (y[m] == 0)).sum())
        fn = float(((pred == 0) & (y[m] == 1)).sum())
        metrics["oof_f1"] = float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
    # full fit
    n_est = int(np.mean(best_iters)) if best_iters else cfg["n_estimators"]
    n_est = max(20, min(cfg["n_estimators"], int(n_est * 1.1)))
    full, _ = _fit_one(X, y, w, None, None, None, cfg["params"], n_est, cfg["early_stopping"], seed)
    booster = full.booster_
    dm = booster.dump_model()
    bias = float(dm["average_output"][0]) if dm.get("average_output") else 0.0
    trees = export_booster(booster, feats)
    head_obj = Head(feats, trees, a=1.0, b=bias)
    # Platt scaling on OOF raw scores (a * raw + b); raw here = trees + bias == LightGBM raw_score
    if len(np.unique(y)) >= 2 and (oof != 0).any():
        lr = LogisticRegression(C=1e6, max_iter=1000)
        lr.fit(oof[oof != 0].reshape(-1, 1), y[oof != 0])
        head_obj.a, head_obj.b = float(lr.coef_[0][0]), float(lr.intercept_[0])
    # consistency check: exported trees must reproduce LightGBM raw scores
    raw_lgb = booster.predict(X.iloc[:200], raw_score=True)
    raw_np = head_obj.raw(X.iloc[:200].to_numpy(dtype=float))
    metrics["export_max_abs_diff"] = float(np.max(np.abs(raw_lgb - raw_np))) if len(raw_lgb) else 0.0
    metrics["n_trees"] = len(trees)
    metrics["n_estimators"] = n_est
    imp = sorted(zip(feats, booster.feature_importance("gain")), key=lambda t: -t[1])[:15]
    metrics["top_features"] = [f for f, _ in imp]
    return head_obj, metrics


def main(argv=None, should_stop=None, progress=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--data", default=None, help="features dir (overrides config)")
    ap.add_argument("--out", default=None, help="model output path (overrides config)")
    ap.add_argument("--holdout", type=float, default=0.0, help="fraction of site groups held out for evaluation")
    ap.add_argument("--heads", default=None, help="comma list of heads to train (default: config)")
    ap.add_argument("--exclude-groups", default=None, help="comma list of site groups (registrable domains) to leave out")
    ap.add_argument("--no-versions", action="store_true", help="do not keep a timestamped copy of this run")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    data_dir = args.data or cfg["data"]["features_dir"]
    out_path = args.out or cfg["model_path"]
    heads_cfg = cfg["train"]
    heads = [h for h in (args.heads.split(",") if args.heads else heads_cfg["heads"])]
    rng = np.random.default_rng(heads_cfg["seed"])
    trained, report = {}, {}
    holdout_groups = set()
    if args.exclude_groups:
        holdout_groups = {g.strip() for g in args.exclude_groups.split(",") if g.strip()}
        print(f"held-out sites (never used for training, used by Test): {len(holdout_groups)} sites")
    for head in heads:
        if should_stop and should_stop():
            print("stopped by user — saving the heads trained so far")
            break
        df = load_rows(data_dir, "block" if head == "body" else head)
        if args.exclude_groups:
            excl = {g.strip() for g in args.exclude_groups.split(",") if g.strip()}
            df = df[~df["group"].astype(str).isin(excl)]
        if df.empty or df["label"].nunique() < 2:
            print(f"[{head}] skipped (no rows or single class)")
            continue
        if args.holdout and head == "page":
            pass
        t0 = time.time()
        if progress:
            progress((len(report)) / max(1, len(heads)), f"training head {head}")

        labelled = df["label"] >= 0 if "label" in df.columns else np.ones(len(df), dtype=bool)
        n_pos = int((df.loc[labelled, "label"] == 1).sum()) if "label" in df.columns else 0
        print(f"[{head}] training on {int(labelled.sum()):,} labelled rows ({n_pos:,} positive) from "
              f"{df.loc[labelled, 'group'].nunique():,} sites, "
              f"{len(feature_columns(df))} features, {heads_cfg['n_folds']}-fold split by site, "
              f"up to {heads_cfg['n_estimators']} trees per fold …")
        h, m = train_head(df, head, heads_cfg, seed=heads_cfg["seed"])
        m["seconds"] = round(time.time() - t0, 1)
        report[head] = m
        trained[head] = h
        if progress:
            progress(len(report) / max(1, len(heads)), f"trained head {head}")
        print(f"[{head}] rows={m['n_rows']} pos={m['n_pos']} auc={m.get('oof_auc', 0):.3f} f1={m.get('oof_f1', 0):.3f} "
              f"trees={m['n_trees']} export_diff={m['export_max_abs_diff']:.2e} {m['seconds']}s")
        print("    top:", ", ".join(m["top_features"][:8]))
    if not trained:
        print("nothing trained")
        return 1
    config = {"body_threshold": 0.5, "hmm_p_stay1": 0.97, "hmm_p_stay0": 0.95, "author_threshold": 0.5}
    meta = {"version": "0.1.0", "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "langs": ["en", "fa", "ja"], "trainer": "training/train.py", "data_dir": str(data_dir),
            "metrics": {h: {k: round(float(m[k]), 4) for k in ("oof_auc", "oof_f1") if m.get(k) is not None}
                        for h, m in report.items()},
            "rows": {h: int(m["n_rows"]) for h, m in report.items()}}
    if holdout_groups:
        meta["excluded_groups"] = sorted(holdout_groups)      # the held-out sites: never used for training
    save_model(out_path, trained, config, meta)
    _write_card(out_path, report, meta)
    size = Path(out_path).stat().st_size
    print(f"saved {out_path} ({size/1024:.1f} KB)")
    if not args.no_versions and cfg.get("keep_versions", True) and Path(out_path).resolve() == _default_model_path():
        stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d-%H%M%S")   # UTC, matches meta["created"]
        version = Path(out_path).with_name(f"model-{stamp}.json.gz")
        save_model(version, trained, config, meta)
        _write_card(version, report, meta)
        print(f"versioned copy: {version} (select it in the UI under Model)")
    return 0


def _default_model_path() -> Path:
    from minixtract.model import DEFAULT_MODEL_PATH

    return DEFAULT_MODEL_PATH.resolve()


def _write_card(model_path, report, meta):
    lines = ["# mini-xtract model card", "", f"Created: {meta['created']} · trainer: {meta['trainer']} · data: `{meta['data_dir']}`",
             "", "| head | rows | positives | sites | features | trees | OOF AUC | OOF F1 | export diff |",
             "|---|---|---|---|---|---|---|---|---|"]
    for h, m in report.items():
        lines.append(f"| {h} | {m['n_rows']} | {m['n_pos']} | {m['n_groups']} | {m['n_features']} | {m['n_trees']} | "
                     f"{m.get('oof_auc', 0):.3f} | {m.get('oof_f1', 0):.3f} | {m['export_max_abs_diff']:.1e} |")
    lines += ["", "## Top features per head"]
    for h, m in report.items():
        lines.append(f"- **{h}**: " + ", ".join(f"`{f}`" for f in m["top_features"][:10]))
    mp = Path(model_path)
    stem = mp.name[:-len(".json.gz")] if mp.name.endswith(".json.gz") else mp.stem   # Path.stem keeps ".json"
    if stem == "model":
        name = "MODEL_CARD.md"
    elif stem == "smoke":
        name = "SMOKE_MODEL_CARD.md"
    else:
        name = stem + ".card.md"                      # timestamped / custom copies keep their card next to them
    card = mp.with_name(name)
    card.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
