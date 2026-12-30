"""Model storage and inference.

Heads are gradient-boosted trees trained with LightGBM, exported to a compact JSON (arrays per tree) so that
inference needs only NumPy. Each head stores its feature names, so feature order changes never mis-align silently.
A Platt scaling (a, b) fitted on out-of-fold predictions turns raw tree sums into calibrated probabilities.
"""
from __future__ import annotations

import gzip
import json
import math
import os
from pathlib import Path

import numpy as np

FORMAT = "minixtract-trees/1"
DEFAULT_MODEL_PATH = Path(__file__).with_name("models") / "model.json.gz"


class Head:
    __slots__ = ("names", "index", "trees", "a", "b", "bias")

    def __init__(self, names, trees, a=1.0, b=0.0, bias=0.0):
        self.names = list(names)
        self.index = {n: i for i, n in enumerate(self.names)}
        self.trees = [
            {"f": np.asarray(t["f"], dtype=np.int64), "t": np.asarray(t["t"], dtype=np.float64),
             "l": np.asarray(t["l"], dtype=np.int64), "r": np.asarray(t["r"], dtype=np.int64),
             "leaf": np.asarray(t["leaf"], dtype=bool), "v": np.asarray(t["v"], dtype=np.float64)}
            for t in trees
        ]
        self.a, self.b, self.bias = float(a), float(b), float(bias)

    def matrix(self, rows: list[dict], feature_names: list[str]) -> np.ndarray:
        """Build X in this head's column order from dict rows (missing features -> 0)."""
        X = np.zeros((len(rows), len(self.names)), dtype=np.float64)
        for j, name in enumerate(self.names):
            i = feature_names.index(name) if name in feature_names else -1
            if i < 0:
                continue
            try:
                X[:, j] = [row[name] for row in rows]
            except KeyError:
                X[:, j] = [row.get(name, 0.0) for row in rows]
        return np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)

    def raw(self, X: np.ndarray) -> np.ndarray:
        s = np.zeros(X.shape[0], dtype=np.float64)
        n = X.shape[0]
        rows = np.arange(n)
        for t in self.trees:
            feat, thr, left, right, leaf, val = t["f"], t["t"], t["l"], t["r"], t["leaf"], t["v"]
            node = np.zeros(n, dtype=np.int64)
            active = ~leaf[node]
            while active.any():
                idx = rows[active]
                nd = node[idx]
                go_left = X[idx, feat[nd]] <= thr[nd]
                node[idx] = np.where(go_left, left[nd], right[nd])
                active = ~leaf[node]
            s += val[node]
        return s + self.bias

    def predict(self, X: np.ndarray) -> np.ndarray:
        z = np.clip(self.a * self.raw(X) + self.b, -40, 40)
        return 1.0 / (1.0 + np.exp(-z))


class Model:
    def __init__(self, data: dict):
        if data.get("format") != FORMAT:
            raise ValueError(f"unsupported model format {data.get('format')!r}")
        self.data = data
        self.heads = {k: Head(h["features"], h["trees"], h.get("a", 1.0), h.get("b", 0.0), h.get("bias", 0.0))
                      for k, h in data["heads"].items()}
        self.config = data.get("config", {})
        self.meta = {k: v for k, v in data.items() if k not in ("heads", "config", "format")}

    def has(self, name: str) -> bool:
        return name in self.heads

    def predict(self, head: str, rows: list[dict], feature_names: list[str]) -> np.ndarray:
        h = self.heads[head]
        return h.predict(h.matrix(rows, feature_names))


def load_model(path=None) -> Model | None:
    p = Path(path) if path else DEFAULT_MODEL_PATH
    if not p.exists():
        return None
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt", encoding="utf-8") as f:
        return Model(json.load(f))


def export_booster(booster, feature_names: list[str], learning_rate: float = 1.0) -> list[dict]:
    """Flatten a LightGBM booster into per-tree arrays (preorder node numbering)."""
    dumped = booster.dump_model()
    trees = []
    for info in dumped["tree_info"]:
        f, t, l, r, leaf, v = [], [], [], [], [], []

        def visit(node):
            i = len(f)
            if "leaf_value" in node:
                f.append(0); t.append(0.0); l.append(i); r.append(i); leaf.append(True)
                v.append(float(node["leaf_value"]) * learning_rate)
                return i
            f.append(int(node["split_feature"]))
            thr = float(node["threshold"])
            if node.get("decision_type", "<=") in (">", ">="):
                thr = math.nextafter(thr, -math.inf)
            t.append(thr)
            l.append(0); r.append(0); leaf.append(False); v.append(0.0)
            l[i] = visit(node["left_child"])
            r[i] = visit(node["right_child"])
            return i

        visit(info["tree_structure"])
        trees.append({"f": f, "t": t, "l": l, "r": r, "leaf": leaf, "v": v})
    return trees


def save_model(path, heads: dict[str, Head], config: dict, meta: dict):
    data = {
        "format": FORMAT,
        "heads": {
            k: {"features": h.names, "a": h.a, "b": h.b, "bias": h.bias,
                "trees": [{kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in t.items()} for t in h.trees]}
            for k, h in heads.items()
        },
        "config": config,
        **meta,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(data, f, separators=(",", ":"), ensure_ascii=False)
    os.replace(tmp, path)
