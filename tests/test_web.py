import base64
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from minixtract.web import server as srv


@pytest.fixture(scope="module")
def base_url(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("web")
    srv.Handler.cache_dir = tmp / "cache"
    srv.Handler.jobs = srv.JobManager(tmp / "jobs")
    srv.Handler.quiet = True
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", tmp
    httpd.shutdown()


def _get(url):
    with urllib.request.urlopen(url, timeout=20) as r:
        return r.status, r.read()


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def test_index_and_status(base_url):
    url, _ = base_url
    status, html = _get(url + "/")
    assert status == 200 and b"mini" in html and b"/api/extract" in html
    status, fav = _get(url + "/favicon.svg")
    assert status == 200 and fav.startswith(b"<svg")
    code, st = _get(url + "/api/status")
    st = json.loads(st)
    assert code == 200 and st["version"] and "model" in st and "data" in st and "extras" in st
    assert st["model"]["active"] in ("trained", "heuristic")


def test_extract_html_and_errors(base_url):
    url, _ = base_url
    html = open("examples/fa.html", encoding="utf-8").read()
    code, r = _post(url + "/api/extract", {"html": html, "markdown": True, "blocks": True})
    assert code == 200
    assert r["language"] == "fa" and r["dir"] == "rtl" and r["publishedAt"] == "2025-12-31"
    assert r["blocks"] and any(b["selected"] for b in r["blocks"]) and r["markdown"].startswith("# ")
    assert "elapsedMs" in r and r["modelRequested"] in ("auto", "heuristic", "smoke", "trained")
    # base64 input keeps bytes intact (important for Shift_JIS / EUC-JP pages)
    code, r2 = _post(url + "/api/extract", {"html_b64": base64.b64encode(html.encode("utf-8")).decode(), "lang": "fa"})
    assert code == 200 and r2["title"] == r["title"]
    assert _post(url + "/api/extract", {})[0] == 400
    assert _post(url + "/api/extract", {"url": "ftp://example.org/x"})[0] == 400
    assert _post(url + "/api/extract", {"url": "http://127.0.0.1:1/"})


def test_examples_and_jobs(base_url):
    url, tmp = base_url
    status, ex = _get(url + "/api/examples/ja.html")
    assert status == 200 and "書き込み".encode() in ex
    code, j = _post(url + "/api/job/verify", {})
    assert code == 200 and j["job"]["kind"] == "verify"
    import time

    for _ in range(50):
        _, st = _get(url + "/api/job")
        st = json.loads(st)
        if st["job"]["state"] != "running":
            break
        time.sleep(0.1)
    assert st["job"]["state"] == "done"
    assert json.loads(_get(url + "/api/status")[1])["job"]["kind"] == "verify"
