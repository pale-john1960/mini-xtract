import gzip
import json
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from training import newsxlm
from training.cache import Cache
from training.feeds import read_page


def _page(lang: str, n: int) -> dict:
    html = f'<html lang="{lang}"><head><title>t</title></head><body><p>{"x" * 600}</p></body></html>'
    return {"uuid": f"{lang}-{n:03d}", "language": lang, "site": f"site{n}.example", "url": f"https://site{n}.example/{n}",
            "html": html,
            "annotations": [{"xpath": "/html/body/p", "text": "body text " * 5, "labels": ["text"]},
                            {"xpath": "/html/head/title", "text": f"Title {lang} {n}", "labels": ["title"]},
                            {"xpath": "/html/body/time", "text": "2026-05-04", "labels": ["publication_date"]}]}


def _write_shard(path: Path, rows: list[dict]):
    tbl = pa.table({"uuid": [r["uuid"] for r in rows], "language": [r["language"] for r in rows],
                    "site": [r["site"] for r in rows], "url": [r["url"] for r in rows], "html": [r["html"] for r in rows],
                    "annotations": [[{"xpath": a["xpath"], "text": a["text"], "labels": a["labels"]} for a in r["annotations"]]
                                    for r in rows],
                    "screenshot": [b"\x00" * 10 for _ in rows]})
    pq.write_table(tbl, path)


def test_cache_put_get_verify(tmp_path):
    c = Cache(tmp_path / "c")
    c.put("a/1", b"<html>hello</html>", origin="x")
    assert c.has("a/1")
    assert c.get("a/1") == b"<html>hello</html>"
    assert c.get("a/1", verify=False) == b"<html>hello</html>"
    # tamper with the stored file -> verification drops the entry
    p = c.path("a/1")
    p.write_bytes(p.read_bytes()[:-3])
    assert c.get("a/1") is None
    assert not c.has("a/1")
    c.put("a/2", b"<html>ok</html>")
    c.put("a/3", b"<html>short</html>")
    res = c.verify_all(integrity=lambda d, e: b"ok" in d)
    assert res["ok"] == 1 and res["broken"] == ["a/3"]
    assert c.keys("a/") == ["a/2"]


def test_newsxlm_download_caps_labels_and_resume(tmp_path, monkeypatch):
    rows = [_page("en", i) for i in range(3)] + [_page("fa", i) for i in range(2)] + [_page("de", 1)]
    shard = tmp_path / "0000.parquet"
    _write_shard(shard, rows)
    cache_dir = tmp_path / "cache"
    logs = []
    res = newsxlm.download(langs=("en", "fa"), max_per_lang=2, max_mb=600, cache_dir=str(cache_dir),
                           shards=[str(shard)], delay=0, log=logs.append)
    assert res["pages"] == {"en": 2, "fa": 2}
    labels = [json.loads(l) for l in (cache_dir / "newsxlm" / "labels.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()]
    assert len(labels) == 4
    assert {l["lang"] for l in labels} == {"en", "fa"}
    assert labels[0]["title"].startswith("Title") and labels[0]["date"] == "2026-05-04" and labels[0]["body"]
    html = read_page(str(cache_dir), labels[0]["file"])
    assert b"<html" in html
    # resume: finished shards are skipped (the shard file may even be gone) and nothing is re-downloaded
    shard.unlink()
    res2 = newsxlm.download(langs=("en", "fa"), max_per_lang=2, max_mb=600, cache_dir=str(cache_dir),
                            shards=[str(shard)], delay=0, log=logs.append)
    assert res2["pages"] == {"en": 2, "fa": 2}
    assert "caps reached" in " ".join(logs) or res2["shards_done"] == 1


def test_newsxlm_verify_refetches_only_broken_pages(tmp_path):
    rows = [_page("ja", i) for i in range(3)]
    shard = tmp_path / "0000.parquet"
    _write_shard(shard, rows)
    cache_dir = tmp_path / "cache"
    newsxlm.download(langs=("ja",), max_per_lang=3, cache_dir=str(cache_dir), shards=[str(shard)], delay=0, log=lambda m: None)
    c = Cache(cache_dir)
    keys = sorted(c.keys("newsxlm/"))
    assert len(keys) == 3
    c.path(keys[0]).write_bytes(b"not gzip")
    res = newsxlm.verify(str(cache_dir), log=lambda m: None)
    assert len(res["broken"]) == 1 and res["ok"] == 2
    labels = [l for l in (cache_dir / "newsxlm" / "labels.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()]
    assert len(labels) == 2
    # the shard is revisited and only the missing page is restored
    res2 = newsxlm.download(langs=("ja",), max_per_lang=3, cache_dir=str(cache_dir), shards=[str(shard)], delay=0, log=lambda m: None)
    assert res2["pages"] == {"ja": 3}
    assert len(Cache(cache_dir).keys("newsxlm/")) == 3
