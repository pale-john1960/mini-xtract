"""NewsXLM gold-label loader (https://huggingface.co/datasets/ispras-crawlers/newsxlm).

29,081 manually annotated news pages in 56 languages. Each row has the HTML and `annotations`:
[{xpath, text, labels}] with labels among title / publication_date / text / author / tag.
We use the annotation *text* (no xpath resolution needed) to build gold fields.

The dataset is ~48 GB because of screenshots and extra HTML columns; this loader reads only the
needed columns from the auto-converted parquet shards, and only the row groups of the requested
languages, so a full en/fa/ja pass is a few GB of traffic. It is resumable (state file per shard).

Usage:
  python -m training.newsxlm --langs en,fa,ja --max-per-lang 2000 --out data/newsxlm
Note: the dataset card states no license; verify that your use complies with the authors' terms.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

from minixtract.dates import parse_dates
from minixtract.text import key as norm_key

PARQUET_API = "https://datasets-server.huggingface.co/parquet?dataset={repo}"
COLUMNS = ["uuid", "language", "site", "url", "html", "annotations"]


def list_shards(repo: str) -> list[str]:
    import urllib.request

    with urllib.request.urlopen(PARQUET_API.format(repo=repo), timeout=60) as r:
        data = json.load(r)
    return [f["url"] for f in data.get("parquet_files", [])]


def _open(url: str):
    import fsspec

    headers = {}
    tok = os.environ.get("HF_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    return fsspec.filesystem("https", headers=headers or None).open(url, "rb", block_size=8 * 2**20)


def shard_records(url: str, langs: set[str]) -> list[dict]:
    """Yield {uuid, language, site, url, html, gold} for rows in `langs` of one parquet shard."""
    import pyarrow.parquet as pq

    out = []
    with _open(url) as fh:
        pf = pq.ParquetFile(fh)
        for rg in range(pf.metadata.num_row_groups):
            lang_col = pf.read_row_group(rg, columns=["language"]).column("language").to_pylist()
            if not any(l in langs for l in lang_col):
                continue
            tbl = pf.read_row_group(rg, columns=COLUMNS)
            for row in tbl.to_pylist():
                if row["language"] not in langs:
                    continue
                gold = _gold_from_annotations(row.get("annotations") or [])
                if not gold["text"]:
                    continue
                out.append({"uuid": row["uuid"], "language": row["language"], "site": row["site"], "url": row["url"],
                            "html": row["html"], "gold": gold})
    return out


def _gold_from_annotations(anns: list) -> dict:
    text, title, date_raw, authors = [], [], [], []
    for a in anns:
        t = (a.get("text") or "").strip()
        if not t:
            continue
        for lab in a.get("labels") or []:
            if lab == "text":
                text.append(t)
            elif lab == "title":
                title.append(t)
            elif lab == "publication_date":
                date_raw.append(t)
            elif lab == "author":
                authors.append(t)
    date = None
    for d in date_raw:
        c = [c for c in parse_dates(d, lang=None) if c.iso_date and not c.relative]
        if c:
            date = max(c, key=lambda c: (c.precision == "day", c.score)).iso_date
            break
    return {"text": "\n".join(text), "title": title[0] if title else None, "date": date, "date_raw": date_raw[0] if date_raw else None,
            "authors": authors[:5]}


def download(repo: str, langs: list[str], out: str, max_per_lang: int | None = None, delay: float = 1.0, shards=None) -> dict:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"done": []}
    counts = {l: 0 for l in langs}
    files = {l: open(out_dir / f"{l}.jsonl", "a", encoding="utf-8") for l in langs}
    for l in langs:
        p = out_dir / f"{l}.jsonl"
        if p.exists():
            counts[l] = sum(1 for _ in open(p, encoding="utf-8"))
    urls = shards or list_shards(repo)
    for i, url in enumerate(urls):
        if url in state["done"] or all(max_per_lang and counts[l] >= max_per_lang for l in langs):
            if url in state["done"]:
                continue
            break
        t0 = time.time()
        try:
            recs = shard_records(url, set(langs))
        except Exception as e:  # noqa: BLE001
            print(f"[{i+1}/{len(urls)}] failed {url.rsplit('/', 1)[-1]}: {type(e).__name__}: {str(e)[:80]}")
            time.sleep(10)
            continue
        for r in recs:
            l = r["language"]
            if max_per_lang and counts[l] >= max_per_lang:
                continue
            files[l].write(json.dumps(r, ensure_ascii=False) + "\n")
            counts[l] += 1
        for f in files.values():
            f.flush()
        state["done"].append(url)
        state_path.write_text(json.dumps(state))
        print(f"[{i+1}/{len(urls)}] {url.rsplit('/', 1)[-1]}: +{len(recs)} ({time.time()-t0:.1f}s) total={counts}")
        time.sleep(delay)
    for f in files.values():
        f.close()
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="ispras-crawlers/newsxlm")
    ap.add_argument("--langs", default="en,fa,ja")
    ap.add_argument("--max-per-lang", type=int, default=None)
    ap.add_argument("--out", default="data/newsxlm")
    ap.add_argument("--delay", type=float, default=1.0)
    ap.add_argument("--list", action="store_true", help="only list shards")
    args = ap.parse_args(argv)
    if args.list:
        for u in list_shards(args.repo):
            print(u)
        return 0
    print(download(args.repo, args.langs.split(","), args.out, args.max_per_lang, args.delay))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def to_labels(newsxlm_dir: str, raw_dir: str, labels_path: str, langs=("en", "fa", "ja")) -> int:
    """Convert downloaded NewsXLM jsonl into the labels.jsonl format used by training.dataset.build."""
    raw = Path(raw_dir) / "newsxlm"
    n = 0
    with open(labels_path, "a", encoding="utf-8") as out:
        for lang in langs:
            p = Path(newsxlm_dir) / f"{lang}.jsonl"
            if not p.exists():
                continue
            d = raw / lang
            d.mkdir(parents=True, exist_ok=True)
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                fp = d / f"{r['uuid']}.html"
                if not fp.exists():
                    fp.write_text(r["html"], encoding="utf-8")
                g = r["gold"]
                out.write(json.dumps({
                    "url": r["url"], "host": r["site"] or r["url"].split("/")[2] if "/" in r["url"] else r["site"],
                    "lang": lang, "kind": "article", "file": str(fp.relative_to(raw_dir)),
                    "title": g["title"], "date": g["date"], "authors": g["authors"], "body": g["text"] or None,
                    "body_source": "newsxlm-gold", "date_raw": g["date_raw"],
                }, ensure_ascii=False).replace("\u2028", "\\u2028").replace("\u2029", "\\u2029") + "\n")
                n += 1
    print(f"wrote {n} label rows to {labels_path}")
    return n
