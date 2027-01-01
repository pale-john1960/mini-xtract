"""Benchmark-dataset importers: cached resumable archive download, label schema, WebMainBench parsing."""
import gzip
import json
import os
import tarfile

from training import benchmarks as b
from training.cache import Cache

from test_download_http import RangeServer


def test_fetch_is_resumable_and_cached(tmp_path):
    blob = os.urandom(300_000)
    srv = RangeServer(blob)
    dest = tmp_path / "downloads" / "x.tar.gz"
    try:
        logs = []
        dest.parent.mkdir(parents=True)
        part = dest.with_name(dest.name + ".part")
        part.write_bytes(blob[:100_000])                       # a previous run stopped halfway
        assert b.fetch(srv.url, dest, log=logs.append) == dest
        assert dest.read_bytes() == blob and not part.exists()
        assert any("resuming at 0.1 MB" in m for m in logs)
        n = len(srv.hits)
        assert b.fetch(srv.url, dest, log=logs.append) == dest     # complete file: reused, no request
        assert len(srv.hits) == n and any("using saved" in m for m in logs)
    finally:
        srv.close()


def _wcxb_archive(path, n=3):
    """A tiny WCXB-style tarball: dev/html/<id>.html.gz + dev/ground-truth/<id>.json."""
    with tarfile.open(path, "w:gz") as tf:
        for i in range(n):
            html = f'<html><head><title>T{i}</title></head><body><p>{"page body text " * 60}</p></body></html>'
            data = gzip.compress(html.encode())
            info = tarfile.TarInfo(f"repo-dev/html/{i}.html.gz"); info.size = len(data)
            tf.addfile(info, __import__("io").BytesIO(data))
            gt = json.dumps({"url": f"https://site{i}.example/a", "ground_truth": {"main_content": "page body text " * 60,
                           "title": f"T{i}", "author": "Writer", "publish_date": "2019-05-04"}}).encode()
            info = tarfile.TarInfo(f"repo-dev/ground-truth/{i}.json"); info.size = len(gt)
            tf.addfile(info, __import__("io").BytesIO(gt))


def test_wcxb_import_stores_pages_and_gold_labels(tmp_path):
    arch = tmp_path / "wcxb.tar.gz"
    _wcxb_archive(arch)
    cache_dir = tmp_path / "cache"
    logs = []
    res = b.import_wcxb(cache_dir, archive=arch, log=logs.append)
    assert res == {"wcxb": 3}
    rows = [json.loads(l) for l in (cache_dir / "bench" / "labels.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()]
    assert len(rows) == 3 and {r["title"] for r in rows} == {"T0", "T1", "T2"}
    assert rows[0]["date"] == "2019-05-04" and rows[0]["authors"] == ["Writer"] and rows[0]["lang"] == "en"
    assert rows[0]["body_source"] == "wcxb-gold" and rows[0]["host"].endswith(".example")
    c = Cache(cache_dir)
    assert all(c.has(r["file"][:-3]) for r in rows)              # pages are in the verified cache
    # rerun: nothing duplicated, nothing re-stored
    assert b.import_wcxb(cache_dir, archive=arch, log=logs.append) == {"wcxb": 0}
    assert b.label_counts(cache_dir) == {"en": 3}


def test_webmainbench_import_parses_main_html(tmp_path):
    p = tmp_path / "webmainbench_545.jsonl"
    main = "<div><p>" + "main content sentence " * 80 + "</p></div>"
    page = ('<html lang="ja"><head><title>記事のタイトル</title></head><body><nav>menu</nav>' + main
            + '<footer>foot</footer></body></html>')
    with open(p, "w", encoding="utf-8") as f:
        f.write(json.dumps({"html": page, "main_html": main, "url": "https://jp.example.co.jp/x", "track_id": "a/1",
                            "meta": {"language": "ja", "title": "記事のタイトル", "date": "2024-01-05"}}) + "\n")
        f.write("not json\n")
        f.write(json.dumps({"html": "", "url": "https://x.example"}) + "\n")             # skipped
    cache_dir = tmp_path / "cache"
    res = b.import_webmainbench(cache_dir, path=p, log=lambda m: None)
    assert res == {"webmainbench": 1}
    rows = [json.loads(l) for l in (cache_dir / "bench" / "labels.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()]
    assert rows[0]["lang"] == "ja" and rows[0]["date"] == "2024-01-05" and rows[0]["title"] == "記事のタイトル"
    assert "main content sentence" in rows[0]["body"] and "menu" not in rows[0]["body"]
    assert rows[0]["file"] == "bench/webmainbench/a_1.gz" and rows[0]["host"] == "example.co.jp"
