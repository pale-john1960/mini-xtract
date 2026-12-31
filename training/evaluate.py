"""End-to-end evaluation: body F1 (tokens for en/fa, character bigrams for ja), field accuracy, baselines.

Usage:
  python -m training.evaluate --labels data/raw/labels.jsonl --raw data/raw --model minixtract/models/model.json.gz
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from minixtract.extract import extract
from minixtract.model import load_model
from minixtract.text import key as norm_key, token_f1, tokens_for_metric

LANG_CODE = {"en": "en", "fa": "fa", "ja": "ja"}


def body_f1(pred: str, gold: str, lang: str) -> float:
    return token_f1(tokens_for_metric(pred, lang), tokens_for_metric(gold, lang))


def title_ok(pred: str | None, gold: str | None) -> bool:
    if not gold:
        return True
    if not pred:
        return False
    return token_f1(tokens_for_metric(pred, "en"), tokens_for_metric(gold, "en")) >= 0.9


def authors_ok(pred: list[str], gold: list[str]) -> bool:
    p = {norm_key(x) for x in pred if norm_key(x)}
    g = {norm_key(x) for x in gold if norm_key(x)}
    return p == g


def score_page(r: dict | None, lab: dict) -> dict:
    lang = lab.get("lang") or "en"
    out = {"lang": lang, "kind": lab.get("kind", "article"), "host": lab.get("host", "")}
    if lab.get("kind", "article") != "article":
        out["is_article_correct"] = bool(r) and not r["isArticle"]
        return out
    out["is_article_correct"] = bool(r) and r["isArticle"]
    out["body_f1"] = body_f1(r["bodyText"], lab["body"], lang) if (r and lab.get("body")) else None
    out["title_ok"] = title_ok(r["title"] if r else None, lab.get("title")) if lab.get("title") else None
    out["author_ok"] = authors_ok(r["authors"] if r else [], lab.get("authors") or []) if lab.get("authors") else None
    out["date_ok"] = (r["publishedAt"] == lab["date"]) if (r and lab.get("date")) else None
    return out


def aggregate(rows: list[dict]) -> dict:
    def mean(vals):
        vals = [v for v in vals if v is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    def rate(vals):
        vals = [v for v in vals if v is not None]
        return round(100 * sum(1 for v in vals if v) / len(vals), 1) if vals else None

    f1s = [r.get("body_f1") for r in rows]
    all4 = [r for r in rows if r.get("body_f1") is not None and r.get("title_ok") is not None
            and r.get("date_ok") is not None]
    return {
        "pages": len(rows),
        "body_mean_f1": mean(f1s),
        "body_pass_90": rate([None if f is None else f >= 0.9 for f in f1s]),
        "title_acc": rate([r.get("title_ok") for r in rows]),
        "author_acc": rate([r.get("author_ok") for r in rows]),
        "date_acc": rate([r.get("date_ok") for r in rows]),
        "all4_rate": rate([None if (r["body_f1"] is None or r["title_ok"] is None or r["date_ok"] is None)
                           else (r["body_f1"] >= 0.9 and r["title_ok"] and r["date_ok"] and r.get("author_ok", True))
                           for r in all4]),
        "is_article_acc": rate([r.get("is_article_correct") for r in rows]),
    }


# ---------------------------------------------------------------- baselines
def run_trafilatura(html: str, url) -> dict:
    import trafilatura

    txt = trafilatura.extract(html, url=url, include_comments=False, include_tables=True, output_format="txt") or ""
    md = trafilatura.extract_metadata(html, default_url=url) or {}
    authors = []
    a = getattr(md, "author", None)
    if a:
        authors = [x.strip() for x in re.split(r"\s*[,;]\s*|\s+and\s+", a) if x.strip()]
    date = getattr(md, "date", None)
    return {"bodyText": txt, "title": getattr(md, "title", None), "authors": authors, "publishedAt": date[:10] if date else None,
            "isArticle": bool(txt)}


def run_readability(html: str, url) -> dict:
    from readability import Document

    d = Document(html)
    t = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", d.summary(html_partial=True) or "")).strip()
    return {"bodyText": t, "title": d.short_title(), "authors": [], "publishedAt": None, "isArticle": bool(t)}


def run_heuristic(html: str, url, lang) -> dict:
    return extract(html, url=url, model=False, lang=lang)


def run_model(html: str, url, lang, model) -> dict:
    return extract(html, url=url, model=model, lang=lang)


def evaluate(labels_path: str, raw_dir: str, model_path: str | None, langs=("en", "fa", "ja"), baselines=("heuristic", "trafilatura", "readability"),
             limit_per_lang: int | None = None, min_body_tokens: int = 20, hosts=None, by_host: bool = False,
             progress=None, log=print) -> pd.DataFrame:
    """Evaluate extractors on labelled pages. `hosts` restricts to a set of registrable domains (holdout)."""
    from .dataset import registrable

    model = load_model(model_path) if model_path else None
    hosts = {h.strip() for h in hosts} if hosts else None
    pages = defaultdict(list)
    lines = []
    for lp in str(labels_path).split(","):
        if Path(lp).exists():
            lines.extend(Path(lp).read_text(encoding="utf-8").split("\n"))
    for line in lines:
        if not line.strip():
            continue
        lab = json.loads(line)
        if hosts is not None and registrable(lab.get("host") or "") not in hosts:
            continue
        if lab.get("kind", "article") != "article" or not lab.get("body"):
            continue
        if len(tokens_for_metric(lab["body"], lab.get("lang") or "en")) < min_body_tokens:
            continue
        if limit_per_lang and len(pages[lab.get("lang") or "en"]) >= limit_per_lang:
            continue
        pages[lab.get("lang") or "en"].append(lab)
    runners = {"heuristic": lambda h, u, l: run_heuristic(h, u, l)}
    if model is not None:
        runners["model"] = lambda h, u, l: run_model(h, u, l, model)
    for b in baselines:
        if b == "trafilatura":
            runners["trafilatura"] = lambda h, u, l: run_trafilatura(h, u)
        elif b == "readability":
            runners["readability"] = lambda h, u, l: run_readability(h, u)
    results = []
    for lang in langs:
        for name, fn in runners.items():
            rows = []
            if pages.get(lang):
                log(f"  scoring {name} on {len(pages.get(lang, []))} {lang} pages …")
            for n_done, lab in enumerate(pages.get(lang, []), 1):
                from .feeds import read_page

                if progress and n_done % 25 == 0:
                    progress(n_done / max(1, len(pages.get(lang, []))), f"testing {name} · {lang} {n_done}/{len(pages.get(lang, []))}")

                html = read_page(raw_dir, lab["file"])
                try:
                    r = fn(html, lab.get("url"), lang)
                except Exception as e:  # noqa: BLE001
                    r = None
                    print(f"  {name} failed on {lab.get('url')}: {type(e).__name__}")
                rows.append(score_page(r, lab))
            if rows:
                agg = aggregate(rows)
                agg.update({"lang": lang, "extractor": name})
                results.append(agg)
                if by_host:
                    for host in sorted({r["host"] for r in rows}):
                        sub = aggregate([r for r in rows if r["host"] == host])
                        sub.update({"lang": lang, "extractor": name, "host": host})
                        results.append(sub)
    df = pd.DataFrame(results)
    cols = ["lang", "extractor", "host", "pages", "body_mean_f1", "body_pass_90", "title_acc", "author_acc", "date_acc", "all4_rate"]
    return df[[c for c in cols if c in df.columns]] if len(df) else df


def to_markdown(df: pd.DataFrame) -> str:
    """Markdown table; falls back to a plain formatter when the optional `tabulate` package is missing."""
    if not len(df):
        return "_no results_"
    try:
        return df.to_markdown(index=False)
    except (ImportError, ModuleNotFoundError):
        pass
    cols = list(df.columns)
    cell = lambda v: "" if v is None or (isinstance(v, float) and v != v) else (f"{v:g}" if isinstance(v, float) else str(v))  # noqa: E731
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/raw/labels.jsonl")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--model", default="minixtract/models/model.json.gz")
    ap.add_argument("--out", default="benchmarks/RESULTS.md")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--hosts", default=None, help="comma list of registrable domains to evaluate on (holdout)")
    ap.add_argument("--by-host", action="store_true")
    args = ap.parse_args(argv)
    df = evaluate(args.labels, args.raw, args.model, limit_per_lang=args.limit,
                  hosts=args.hosts.split(",") if args.hosts else None, by_host=args.by_host)
    md = to_markdown(df)
    print(md)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("# mini-xtract results\n\n" + md + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
