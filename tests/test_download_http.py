"""The HTTP path of the NewsXLM downloader: range reads, rate-limit handling, honest error classification.

Regression tests for the failure the user hit: Hugging Face answered HTTP 429 (rate limit), the previous
HTTP layer wrapped it as FileNotFoundError and the shard was recorded as permanently "missing".
"""
import json
import os
import random
import re
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from training import newsxlm
from test_cache import _page, _write_shard


class RangeServer:
    """Serves one blob with Range support.

    redirect=True mimics Hugging Face: `/resolve/<name>` answers 302 -> `/storage/<name>?X-Amz-Expires=600`
    (a signed link) and only `/storage/` serves bytes. `rate_limit_first` makes the first N requests answer 429
    with HF's `RateLimit` header; `expire_after` makes the storage link answer 403 once it has been used N times.
    """

    def __init__(self, blob: bytes, rate_limit_first: int = 0, token: str | None = None, redirect: bool = False,
                 expire_after: int | None = None):
        self.blob, self.hits, self.token_required = blob, [], token
        self.expire_after, self.storage_hits = expire_after, 0
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                path = urllib.parse.urlparse(self.path).path
                is_storage = path.startswith("/storage/")
                outer.hits.append((self.headers.get("Range"), self.headers.get("Authorization"), is_storage))
                if outer.token_required and not is_storage and self.headers.get("Authorization") != f"Bearer {outer.token_required}":
                    self.send_response(401); self.send_header("Content-Length", "0"); self.end_headers(); return
                if len(outer.hits) <= rate_limit_first:
                    self.send_response(429); self.send_header("RateLimit", '"resolvers";r=0;t=1')
                    self.send_header("Content-Length", "0"); self.end_headers(); return
                if is_storage:
                    outer.storage_hits += 1
                    if outer.expire_after is not None and outer.storage_hits > outer.expire_after:
                        outer.storage_hits = 0
                        self.send_response(403); self.send_header("Content-Length", "0"); self.end_headers(); return
                elif redirect:
                    self.send_response(302)
                    self.send_header("Location", f"/storage/shard.parquet?X-Amz-Expires=600&sig=abc")
                    self.send_header("Content-Length", "0"); self.end_headers(); return
                rng = self.headers.get("Range")
                size = len(outer.blob)
                body = None
                if rng and rng.startswith("bytes=-"):
                    n = min(int(rng[7:]), size)
                    start, end, status = size - n, size - 1, 206
                    body = outer.blob[start:]
                    self.send_response(status)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                elif rng:
                    m = re.match(r"bytes=(\d+)-(\d*)$", rng)
                    start = int(m.group(1))
                    end = min(int(m.group(2)) if m.group(2) else size - 1, size - 1)
                    if start >= size:
                        self.send_response(416); self.send_header("Content-Length", "0"); self.end_headers(); return
                    body = outer.blob[start:end + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                else:
                    body = outer.blob
                    self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):  # quiet
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{port}/{'resolve' if redirect else ''}{'/' if redirect else ''}shard.parquet"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @property
    def resolver_hits(self):
        return [h for h in self.hits if not h[2]]

    @property
    def storage_hits_(self):
        return [h for h in self.hits if h[2]]

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def scale0(monkeypatch):
    monkeypatch.setenv("MINIXTRACT_RETRY_SCALE", "0")
    monkeypatch.delenv("HF_TOKEN", raising=False)


def test_range_file_reads_exact_bytes_with_read_ahead(scale0):
    blob = bytes(random.Random(1).randbytes(3_500_000))
    srv = RangeServer(blob)
    try:
        logs = []
        fh = newsxlm.HttpRangeFile(srv.url, log=logs.append)
        assert fh.seek(0, 2) == len(blob)             # one suffix request: size + footer
        assert srv.hits[0][0] == "bytes=-65536"
        rnd = random.Random(2)
        for _ in range(40):                           # random reads match the blob byte for byte
            pos = rnd.randrange(len(blob))
            n = rnd.choice([1, 7, 1000, 100_000])
            fh.seek(pos)
            assert fh.read(n) == blob[pos:pos + n]
        fh.seek(0)
        assert fh.read() == blob                      # whole file
        fh.seek(-10, 2)
        assert fh.read() == blob[-10:]
        assert fh.read() == b"" and fh.read(5) == b""
        # every request logged with its status, identity encoding requested
        assert all("-> 206" in m for m in logs if m.startswith("  GET"))
        fh._session.headers["Accept-Encoding"] == "identity"
        assert fh.bytes_downloaded >= len(blob)
        assert fh.n_requests < 40 + 5                 # read-ahead served small reads from the buffer
    finally:
        fh.close()
        srv.close()


def test_range_file_retries_rate_limit_then_succeeds(scale0):
    blob = os.urandom(300_000)
    srv = RangeServer(blob, rate_limit_first=2)
    try:
        logs = []
        fh = newsxlm.HttpRangeFile(srv.url, log=logs.append, backoff=(1, 1, 1, 1))
        assert fh.read(1000) == blob[:1000]
        assert fh.n_rate_limited == 2 and fh.n_requests == 4 and len(srv.hits) == 4   # tail: 2x429 + 206, then the data read
        assert sum("429 rate-limited" in m for m in logs) == 2
        assert any("token" in m for m in logs)        # tells the user how to raise the limit
        assert any("quota resets in 1s" in m for m in logs)   # HF's RateLimit header is honoured
    finally:
        fh.close()
        srv.close()


def test_range_file_hard_errors(scale0):
    srv = RangeServer(b"abc")
    try:
        fh = newsxlm.HttpRangeFile(srv.url, log=lambda m: None)
        with pytest.raises(newsxlm.HttpError) as ei:
            fh._get_range(10, 12)                     # beyond the end -> 416, not "missing"
        assert ei.value.status == 416 and newsxlm._classify(ei.value)[0] == "other"
    finally:
        fh.close()
        srv.close()
    srv = RangeServer(b"abc", token="hf_secret")
    try:
        fh = newsxlm.HttpRangeFile(srv.url, log=lambda m: None)          # no token -> 401
        with pytest.raises(newsxlm.HttpError) as ei:
            fh._ensure_size()
        assert ei.value.status == 401 and newsxlm._classify(ei.value)[0] == "auth"
        fh.close()
        fh = newsxlm.HttpRangeFile(srv.url, log=lambda m: None, token="hf_secret")
        assert fh.read() == b"abc" and srv.hits[-1][1] == "Bearer hf_secret"
    finally:
        fh.close()
        srv.close()


def test_masked_rate_limit_is_never_missing():
    """The exact chain from the user's log: FileNotFoundError <- AttributeError <- (context) aiohttp 429."""
    class ClientResponseError(Exception):
        status = 429

    try:
        try:
            raise ClientResponseError("429, message='Too Many Requests'")
        except ClientResponseError:
            raise AttributeError("'NoneType' object has no attribute 'copy'")
    except AttributeError:
        try:
            raise FileNotFoundError("https://huggingface.co/datasets/ispras-crawlers/newsxlm/resolve/refs%2Fconvert%2Fparquet/default/train/0031.parquet")  # noqa: E501
        except FileNotFoundError as e:
            masked = e
    assert newsxlm._status_of(masked) == 429
    assert newsxlm._classify(masked) == ("rate", 30)
    # a real 404 that mentions 429 in its URL is still missing; a local missing file too
    assert newsxlm._classify(newsxlm.HttpError(404, "https://huggingface.co/429/x.parquet"))[0] == "missing"
    assert newsxlm._classify(FileNotFoundError("local.parquet"))[0] == "missing"


def test_shard_over_http_matches_local_and_counts_traffic(scale0, tmp_path):
    rows = [_page("en", i) for i in range(3)] + [_page("fa", i) for i in range(2)] + [_page("de", 1)]
    shard = tmp_path / "0000.parquet"
    _write_shard(shard, rows)
    srv = RangeServer(shard.read_bytes())
    try:
        local, _ = newsxlm.shard_records(str(shard), {"en", "fa"}, log=lambda m: None)
        logs = []
        remote, nbytes = newsxlm.shard_records(srv.url, {"en", "fa"}, log=logs.append)
        assert [(r["uuid"], r["gold"]["title"]) for r in remote] == [(r["uuid"], r["gold"]["title"]) for r in local]
        assert len(remote) == 5 and nbytes > 0
        assert any("GET 0000" not in m and "GET shard.parquet" in m and "-> 206" in m for m in logs)
        assert any("downloaded" in m for m in logs)
    finally:
        srv.close()


def test_download_over_http_with_rate_limits(scale0, tmp_path):
    rows = [_page("en", i) for i in range(3)]
    shard = tmp_path / "0000.parquet"
    _write_shard(shard, rows)
    srv = RangeServer(shard.read_bytes(), rate_limit_first=1)
    try:
        cache_dir = tmp_path / "cache"
        logs = []
        res = newsxlm.download(langs=("en",), max_per_lang=5, cache_dir=str(cache_dir), shards=[srv.url], delay=0,
                               log=logs.append, token="hf_test_token")
        assert res["pages"] == {"en": 3}
        assert "auth: HF token hf_te…ken" in " ".join(logs)      # token shown masked, never in full
        assert not any("hf_test_token" in m for m in logs)
        state = json.loads((cache_dir / "newsxlm" / "state.json").read_text())
        assert srv.url in state["done_shards"] and state["traffic_bytes"] > 1000   # tiny shard -> MB rounds to 0.0
        # rerun: nothing to do, no request made
        n = len(srv.hits)
        res2 = newsxlm.download(langs=("en",), max_per_lang=5, cache_dir=str(cache_dir), shards=[srv.url], delay=0,
                                log=lambda m: None)
        assert res2["pages"] == {"en": 3} and len(srv.hits) == n
    finally:
        srv.close()


def test_persistent_rate_limit_is_not_recorded_as_missing(scale0, tmp_path):
    shard = tmp_path / "0000.parquet"
    _write_shard(shard, [_page("en", 1)])
    srv = RangeServer(shard.read_bytes(), rate_limit_first=10_000)      # always 429
    try:
        cache_dir = tmp_path / "cache"
        logs = []
        res = newsxlm.download(langs=("en",), max_per_lang=5, cache_dir=str(cache_dir), shards=[srv.url, srv.url + "?2"],
                               delay=0, retries=2, log=logs.append)
        state = json.loads((cache_dir / "newsxlm" / "state.json").read_text())
        assert state["done_shards"] == {} and state["skipped_shards"] == {}   # never a permanent skip
        assert srv.url in state["failed_shards"] and state["failed_shards"][srv.url].startswith("rate:")
        assert res["failed_shards"] == 2 and res["pages"] == {"en": 0}    # stopped after the 2nd rate-limited shard
        assert any("keeps rate-limiting" in m for m in logs)           # stops with an actionable message
        assert not any("missing" in m for m in logs)
    finally:
        srv.close()


def test_old_missing_verdicts_are_retried(scale0, tmp_path):
    shard = tmp_path / "0000.parquet"
    _write_shard(shard, [_page("en", 1)])
    cache_dir = tmp_path / "cache"
    sp = cache_dir / "newsxlm" / "state.json"
    sp.parent.mkdir(parents=True)
    sp.write_text(json.dumps({"done_shards": {}, "traffic_bytes": 0, "missing_shards": [str(shard)]}))
    logs = []
    res = newsxlm.download(langs=("en",), max_per_lang=5, cache_dir=str(cache_dir), shards=[str(shard)], delay=0,
                           log=logs.append)
    assert res["pages"] == {"en": 1}
    assert any("skipped by a previous run will be tried again" in m for m in logs)
    assert "missing_shards" not in json.loads(sp.read_text())


def test_stop_interrupts_rate_limit_wait(monkeypatch, tmp_path):
    monkeypatch.delenv("MINIXTRACT_RETRY_SCALE", raising=False)       # real waits here
    shard = tmp_path / "0000.parquet"
    _write_shard(shard, [_page("en", 1)])
    srv = RangeServer(shard.read_bytes(), rate_limit_first=10_000)
    try:
        ticks = {"n": 0}

        def stop():
            ticks["n"] += 1
            return ticks["n"] > 3                                       # stop while waiting for the rate limit

        logs = []
        res = newsxlm.download(langs=("en",), max_per_lang=5, cache_dir=str(tmp_path / "cache"), shards=[srv.url],
                               delay=0, log=logs.append, should_stop=stop)
        assert res["pages"] == {"en": 0} and any("stopped by user" in m for m in logs)
    finally:
        srv.close()


def test_failed_shards_clear_when_a_shard_succeeds_later(scale0, tmp_path):
    shard = tmp_path / "0000.parquet"
    _write_shard(shard, [_page("en", 1), _page("en", 2)])
    cache_dir = tmp_path / "cache"
    real = newsxlm.shard_records

    def rate_limited(url, langs=None, log=None, **kw):
        raise newsxlm.HttpError(429, url)

    newsxlm.shard_records = rate_limited
    try:
        res = newsxlm.download(langs=("en",), max_per_lang=5, cache_dir=str(cache_dir), shards=[str(shard)],
                               delay=0, retries=2, log=lambda m: None)
        assert res["failed_shards"] == 1
    finally:
        newsxlm.shard_records = real
    res = newsxlm.download(langs=("en",), max_per_lang=5, cache_dir=str(cache_dir), shards=[str(shard)], delay=0,
                           log=lambda m: None)
    state = json.loads((cache_dir / "newsxlm" / "state.json").read_text())
    assert res["failed_shards"] == 0 and state["failed_shards"] == {} and res["pages"] == {"en": 2}


def test_auth_error_stops_the_run_once(scale0, tmp_path):
    shards = [tmp_path / f"{i}.parquet" for i in range(3)]
    for pth in shards:
        _write_shard(pth, [_page("en", 1)])
    calls = []

    def unauthorized(url, langs=None, log=None, **kw):
        calls.append(url)
        raise newsxlm.HttpError(401, url)

    real = newsxlm.shard_records
    newsxlm.shard_records = unauthorized
    try:
        logs = []
        res = newsxlm.download(langs=("en",), max_per_lang=5, cache_dir=str(tmp_path / "cache"),
                               shards=[str(p) for p in shards], delay=0, log=logs.append)
    finally:
        newsxlm.shard_records = real
    assert len(calls) <= 4 and res["pages"] == {"en": 0}          # in-flight shards only (4 read in parallel), then one clear stop
    assert any("token was rejected" in m for m in logs)


def test_missing_shard_is_skipped_but_not_permanently(scale0, tmp_path):
    shard = tmp_path / "0000.parquet"
    _write_shard(shard, [_page("en", 1)])
    logs = []
    res = newsxlm.download(langs=("en",), max_per_lang=5, cache_dir=str(tmp_path / "cache"),
                           shards=[str(tmp_path / "nope.parquet"), str(shard)], delay=0, log=logs.append)
    state = json.loads((tmp_path / "cache" / "newsxlm" / "state.json").read_text())
    assert res["pages"] == {"en": 1} and res["failed_shards"] == 0
    assert str(tmp_path / "nope.parquet") in state["skipped_shards"] and shard.name not in state["skipped_shards"]


def test_resolver_is_used_once_per_shard(scale0):
    """Hugging Face meters /resolve/ requests per IP: one resolve, every range read straight to storage."""
    blob = os.urandom(2_000_000)
    srv = RangeServer(blob, redirect=True, token="hf_secret")
    try:
        logs = []
        fh = newsxlm.HttpRangeFile(srv.url, log=logs.append, token="hf_secret")
        assert fh.seek(0, 2) == len(blob)
        fh.seek(0)
        assert fh.read(700_000) == blob[:700_000]       # several max_block-sized storage reads
        fh.seek(1_500_000)
        assert fh.read() == blob[1_500_000:]
        assert fh.n_resolver == 1 and fh.n_storage == 3   # tail + two data reads, all straight to storage
        assert len(srv.resolver_hits) == 1 and srv.resolver_hits[0][1] == "Bearer hf_secret"
        assert all(h[1] is None for h in srv.storage_hits_)     # the token never leaves the resolver host
        assert any("signed link valid 10 min" in m for m in logs)
        assert any("-> 302 ->" in m for m in logs)
    finally:
        fh.close()
        srv.close()


def test_expired_signed_link_is_resolved_again(scale0):
    blob = os.urandom(1_000_000)
    srv = RangeServer(blob, redirect=True, expire_after=1)      # link dies after one storage read
    try:
        fh = newsxlm.HttpRangeFile(srv.url, log=lambda m: None)
        assert fh.seek(0, 2) == len(blob)
        fh.seek(100_000)
        assert fh.read(500_000) == blob[100_000:600_000]
        assert fh.n_resolver >= 2 and len(srv.resolver_hits) >= 2
    finally:
        fh.close()
        srv.close()


def test_shard_over_resolver_redirect(scale0, tmp_path):
    rows = [_page("fa", i) for i in range(2)] + [_page("en", 1)]
    shard = tmp_path / "0000.parquet"
    _write_shard(shard, rows)
    srv = RangeServer(shard.read_bytes(), redirect=True)
    try:
        local, _ = newsxlm.shard_records(str(shard), {"fa"}, log=lambda m: None)
        logs = []
        remote, nbytes = newsxlm.shard_records(srv.url, {"fa"}, log=logs.append)
        assert [r["uuid"] for r in remote] == [r["uuid"] for r in local] == ["fa-000", "fa-001"]
        assert len(srv.resolver_hits) == 1 and len(srv.storage_hits_) >= 1   # tiny shard: the tail request holds it all
        assert any("1 to the rate-limited resolver" in m for m in logs)
    finally:
        srv.close()


def test_row_groups_are_skipped_from_footer_statistics(scale0, tmp_path, monkeypatch):
    """A shard sorted by language: row groups whose min/max language excludes the wanted ones need no request."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows = [_page("de", i) for i in range(2)] + [_page("fa", i) for i in range(2)] + [_page("en", 1), _page("ja", 1)]
    shard = tmp_path / "0000.parquet"
    tbl = pa.table({"uuid": [r["uuid"] for r in rows], "language": [r["language"] for r in rows],
                    "site": [r["site"] for r in rows], "url": [r["url"] for r in rows], "html": [r["html"] for r in rows],
                    "annotations": [[{"xpath": a["xpath"], "text": a["text"], "labels": a["labels"]} for a in r["annotations"]]
                                    for r in rows]})
    pq.write_table(tbl, shard, row_group_size=2)                  # 3 row groups: de,de | fa,fa | en,ja

    lang_reads = []
    real = pq.ParquetFile.read_row_group

    def spy(self, i, columns=None, **kw):
        if columns == ["language"]:
            lang_reads.append(i)
        return real(self, i, columns=columns, **kw)

    monkeypatch.setattr(pq.ParquetFile, "read_row_group", spy)
    logs = []
    recs, nbytes = newsxlm.shard_records(str(shard), {"fa", "ja"}, log=logs.append)
    assert sorted(r["language"] for r in recs) == ["fa", "fa", "ja"]
    assert lang_reads == [2]                                      # only the mixed en/ja group needs the language column
    assert any("1/3 row group(s) ruled out by the footer statistics" in m for m in logs)
