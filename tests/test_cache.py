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


def test_error_classification_and_retry(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from training import newsxlm

    # classification
    class _C(Exception):
        def __init__(self, status):
            self.status = status

    e429 = FileNotFoundError("429 Too Many Requests")
    e429.__cause__ = _C(429)
    e404 = FileNotFoundError(".../resolve/.../0003.parquet")
    e404.__cause__ = _C(404)
    assert newsxlm._classify(e429)[0] == "rate" and newsxlm._classify(e429)[1] > 0
    assert newsxlm._classify(e404)[0] == "missing"
    assert newsxlm._classify(OSError("connection timed out"))[0] == "network"
    # hf:// path conversion
    assert newsxlm._hf_path("https://huggingface.co/datasets/a/b/resolve/refs%2Fconvert%2Fparquet/default/train/0003.parquet") == \
        "hf://datasets/a/b@refs/convert/parquet/default/train/0003.parquet"

    # a shard that keeps failing ends up in failed_shards and the run continues
    rows = [_page("en", i) for i in range(2)]
    shard = tmp_path / "0000.parquet"
    _write_shard(shard, rows)
    cache_dir = tmp_path / "cache"

    real = newsxlm.shard_records
    calls = {"n": 0}

    def flaky(url, langs=None, log=None, **kw):
        calls["n"] += 1
        raise FileNotFoundError("429 Too Many Requests")

    monkeypatch.setattr(newsxlm, "shard_records", flaky)
    monkeypatch.setenv("MINIXTRACT_RETRY_SCALE", "0")
    res = newsxlm.download(langs=("en",), max_per_lang=5, cache_dir=str(cache_dir), shards=[str(shard)],
                           delay=0, retries=3, log=lambda m: None)
    assert calls["n"] == 3 and res["failed_shards"] == 1
    # next run: shard state keeps it pending; with the real reader it downloads
    monkeypatch.setattr(newsxlm, "shard_records", real)
    monkeypatch.setenv("MINIXTRACT_RETRY_SCALE", "0")
    res2 = newsxlm.download(langs=("en",), max_per_lang=5, cache_dir=str(cache_dir), shards=[str(shard)],
                            delay=0, log=lambda m: None)
    assert res2["pages"] == {"en": 2}


def test_download_reports_progress_and_skips(tmp_path):
    rows = [_page("en", i) for i in range(2)]  # one shard with rows, one without any wanted language
    empty = dict(rows[0]); empty = {**empty, "language": "de", "uuid": "de-001"}
    s1, s2 = tmp_path / "a.parquet", tmp_path / "b.parquet"
    _write_shard(s1, rows)
    _write_shard(s2, [empty])
    cache_dir = tmp_path / "cache"
    marks = []
    res = newsxlm.download(langs=("en",), max_per_lang=5, cache_dir=str(cache_dir), shards=[str(s1), str(s2)],
                           delay=0, log=lambda m: None, progress=lambda f, l="": marks.append((round(f, 2), l)))
    assert res["pages"] == {"en": 2}
    assert any("no wanted rows" in l for _, l in marks)      # the empty shard is reported in the progress label, not silent
    assert marks[-1][0] == pytest.approx(0.7 * 2 / 2 + 0.3 * 0.4)   # 70% shards scanned + 30% pages/target


def test_download_can_be_stopped(tmp_path):
    rows = [_page("en", i) for i in range(6)]
    shard = tmp_path / "0000.parquet"
    _write_shard(shard, rows)
    cache_dir = tmp_path / "cache"
    state = {"n": 0}

    def stop_after_first_page():
        state["n"] += 1
        return state["n"] > 1

    logs = []
    res = newsxlm.download(langs=("en",), max_per_lang=10, cache_dir=str(cache_dir), shards=[str(shard)],
                           delay=0, log=logs.append, should_stop=stop_after_first_page)
    assert res["pages"]["en"] == 6                       # the in-flight shard finished, then it stopped
    assert any("stopped by user" in m for m in logs)


def test_download_fails_fast_on_repeating_errors(tmp_path, monkeypatch):
    rows = [_page("en", i) for i in range(2)]
    shards = []
    for k in range(2):                      # the fail-fast trips on the second shard
        pth = tmp_path / f"{k:04d}.parquet"
        _write_shard(pth, rows)
        shards.append(str(pth))

    def boom(url, langs=None, log=None, **kw):
        raise TypeError("'NoneType' object is not callable")

    monkeypatch.setattr(newsxlm, "shard_records", boom)
    logs = []
    try:
        monkeypatch.setenv("MINIXTRACT_RETRY_SCALE", "0")
        newsxlm.download(langs=("en",), max_per_lang=5, cache_dir=str(tmp_path / "c"), shards=shards,
                         delay=0, retries=3, log=logs.append)
        raise AssertionError("expected RuntimeError")
    except RuntimeError as e:
        assert "same error repeats" in str(e) and "NoneType" in str(e)


def test_open_transports(monkeypatch, tmp_path):
    import io

    from training import newsxlm

    monkeypatch.delenv("HF_TOKEN", raising=False)
    # local path -> builtin open
    p = tmp_path / "x.parquet"
    pq.write_table(pa.table({"a": [1]}), p)
    with newsxlm._open(str(p), log=lambda m: None) as fh:
        fh.seek(0)

    # https (default) -> our own range reader, URL passed unchanged
    url = "https://huggingface.co/datasets/a/b/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet"
    fh = newsxlm._open(url, log=lambda m: None)
    assert isinstance(fh, newsxlm.HttpRangeFile) and fh.url == url
    fh.close()

    # hf transport -> rewritten hf:// path
    calls = {}

    class FakeFS:
        def open(self, path, mode="rb", **kw):
            calls["path"] = path
            return io.BytesIO(b"x")

    monkeypatch.setattr(newsxlm, "_HF_FS", FakeFS())
    monkeypatch.setenv("MINIXTRACT_TRANSPORT", "hf")
    newsxlm._open(url, log=lambda m: None).read()
    assert calls["path"] == "hf://datasets/a/b@refs/convert/parquet/default/train/0000.parquet"
    monkeypatch.delenv("MINIXTRACT_TRANSPORT")


def test_manifest_save_survives_windows_sharing_violation(tmp_path, monkeypatch):
    """Windows refuses os.replace while another thread/process has manifest.json open (WinError 5)."""
    import os

    import training.cache as cm

    real_replace = os.replace
    calls = {"n": 0}

    def flaky_replace(src, dst, **kw):
        calls["n"] += 1
        if calls["n"] <= 7:                       # a status poll / antivirus holds the file for a moment
            raise PermissionError(5, "Access is denied", str(dst))
        return real_replace(src, dst, **kw)

    monkeypatch.setattr(cm.os, "replace", flaky_replace)
    monkeypatch.setattr(cm.time, "sleep", lambda s: None)
    c = cm.Cache(tmp_path / "c")
    c.put("a/1", b"<html>ok</html>")
    assert calls["n"] == 9 and c.has("a/1")          # 7 refusals + 1 success (page), then the manifest
    assert json.loads((tmp_path / "c" / "manifest.json").read_text())["entries"]["a/1"]["bytes"] == 15

    # replace keeps failing (file held for a long time): the manifest is written in place instead of crashing
    monkeypatch.setattr(cm.os, "replace", lambda *a, **k: (_ for _ in ()).throw(PermissionError(5, "Access is denied")))
    c.put("a/2", b"<html>ok too</html>")
    assert json.loads((tmp_path / "c" / "manifest.json").read_text())["entries"]["a/2"]["bytes"] == 19
    assert not (tmp_path / "c" / "manifest.tmp").exists()


def test_shared_cache_is_one_instance_per_directory(tmp_path):
    from training.cache import Cache

    a = Cache.shared(tmp_path / "s")
    b = Cache.shared(str(tmp_path / "s"))
    assert a is b
    a.put("x/1", b"<html>shared</html>")
    assert b.has("x/1") and (tmp_path / "s" / "x" / "1.html.gz").exists() or b.path("x/1").exists()
    assert Cache.shared(tmp_path / "other") is not a
