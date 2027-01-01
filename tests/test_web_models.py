"""Model selection (several trained models), settings (Hugging Face token) and their guard rails."""
import json
import os
import shutil
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from minixtract.web import models as registry
from minixtract.web import server as srv
from minixtract.web import settings as user_settings

PAGE = '<html lang="en"><head><title>T</title></head><body><article><p>' + "word " * 400 + "</p></article></body></html>"


@pytest.fixture
def base_url(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    smoke = registry.MODELS_DIR / "smoke.json.gz"
    shutil.copy(smoke, models_dir / "smoke.json.gz")
    shutil.copy(smoke, models_dir / "model.json.gz")                      # "latest trained"
    shutil.copy(smoke, models_dir / "model-20261230-090000.json.gz")     # older timestamped copy
    monkeypatch.setattr(registry, "MODELS_DIR", models_dir)
    srv.Handler.cache_dir = tmp_path / "data" / "cache"
    srv.Handler.jobs = srv.JobManager(tmp_path / "data" / "jobs")
    srv.Handler.quiet = True
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", tmp_path
    httpd.shutdown()


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def test_status_lists_every_installed_model(base_url):
    url, _ = base_url
    with urllib.request.urlopen(url + "/api/status", timeout=20) as r:
        st = json.loads(r.read().decode("utf-8"))
    ids = [m["id"] for m in st["models"]]
    assert ids[0] == "model"                                   # latest trained first
    assert set(ids) == {"model", "model-20261230-090000", "smoke"}
    by_id = {m["id"]: m for m in st["models"]}
    assert by_id["model"]["latest"] and by_id["model"]["kind"] == "trained"
    assert by_id["model-20261230-090000"]["kind"] == "trained" and not by_id["model-20261230-090000"]["latest"]
    assert by_id["smoke"]["kind"] == "smoke" and by_id["model"]["file"] == "minixtract/models/model.json.gz"
    assert st["settings"]["hf_token_set"] is False


def test_extract_with_a_chosen_model(base_url):
    url, tmp = base_url
    for choice in ("auto", "model", "model-20261230-090000", "smoke", "heuristic"):
        code, r = _post(url + "/api/extract", {"html": PAGE, "model": choice})
        assert code == 200, (choice, r)
        assert r["modelRequested"] == choice and r["title"] == "T"
        if choice in ("model", "model-20261230-090000"):
            assert r["modelFile"] == str(tmp / "models" / f"{choice}.json.gz")
        elif choice == "smoke":
            assert r["modelFile"] == str(tmp / "models" / "smoke.json.gz")
        else:
            assert r["modelFile"] is None


def test_model_ids_cannot_escape_the_models_directory(base_url, tmp_path):
    url, _ = base_url
    outside = tmp_path / "evil.json.gz"
    shutil.copy(registry.MODELS_DIR / "smoke.json.gz", outside)
    for bad in ("../../evil", "../evil", "smoke.json", "/etc/passwd", "model.json", "smoke/../../evil", "nope"):
        code, r = _post(url + "/api/extract", {"html": PAGE, "model": bad})
        assert code == 400 and "error" in r, bad
    code, r = _post(url + "/api/extract", {"html": PAGE, "model": ""})
    assert code == 200 and r["modelRequested"] == "auto"         # empty = auto, never a path
    assert outside.exists()                                   # nothing outside was touched or used


def test_delete_only_timestamped_copies(base_url, tmp_path):
    url, _ = base_url
    assert _post(url + "/api/model/delete", {"id": "smoke"})[0] == 400
    assert _post(url + "/api/model/delete", {"id": "model"})[0] == 400
    assert _post(url + "/api/model/delete", {"id": "../../evil"})[0] == 400
    code, r = _post(url + "/api/model/delete", {"id": "model-20261230-090000"})
    assert code == 200 and r["removed"] == ["model-20261230-090000.json.gz"]
    assert not (tmp_path / "models" / "model-20261230-090000.json.gz").exists()
    assert (tmp_path / "models" / "model.json.gz").exists() and (tmp_path / "models" / "smoke.json.gz").exists()


def test_hf_token_settings_are_masked_and_validated(base_url, tmp_path, monkeypatch):
    url, tmp = base_url
    monkeypatch.delenv("HF_TOKEN", raising=False)
    code, v = _post(url + "/api/settings", {"hf_token": "hf_abcd1234efgh"})
    assert code == 200 and v["hf_token_set"] is True and v["hf_token_masked"] == "hf_ab…fgh"
    assert v["hf_token_source"] == "settings"
    sp = tmp_path / "data" / "settings.json"
    assert json.loads(sp.read_text())["hf_token"] == "hf_abcd1234efgh"
    assert oct(os.stat(sp).st_mode & 0o777) == "0o600"          # private file
    # the status payload never carries the token itself
    with urllib.request.urlopen(url + "/api/status", timeout=20) as r:
        assert b"hf_abcd1234efgh" not in r.read()
    assert user_settings.hf_token(tmp_path / "data" / "cache") == "hf_abcd1234efgh"
    # invalid values are rejected; an empty value removes the token
    assert _post(url + "/api/settings", {"hf_token": "hf x; rm -rf /"})[0] == 400
    code, v = _post(url + "/api/settings", {"hf_token": ""})
    assert code == 200 and v["hf_token_set"] is False and "hf_token" not in json.loads(sp.read_text())


def test_token_from_environment_is_used_when_no_setting(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_envtoken123")
    monkeypatch.delenv("MINIXTRACT_RETRY_SCALE", raising=False)
    cache_dir = tmp_path / "data" / "cache"
    view = user_settings.public_view(cache_dir)
    assert view["hf_token_set"] and view["hf_token_source"] == "environment HF_TOKEN" and view["hf_token_masked"] == "hf_en…123"
    user_settings.update(cache_dir, {"hf_token": "hf_settings99"})
    assert user_settings.hf_token(cache_dir) == "hf_settings99"          # the form wins over the environment


def test_evaluate_job_scores_the_chosen_model(base_url, tmp_path, monkeypatch):
    """POST /api/job/evaluate {model: id} runs the evaluation on the labelled pages and stores the result per model."""
    url, tmp = base_url
    cache_dir = tmp / "data" / "cache"
    raw = cache_dir / "rss"
    raw.mkdir(parents=True)
    page = ("<html lang=\"en\"><head><title>Hello world</title></head><body><article><p>"
            + " ".join(f"word{i}" for i in range(120)) + "</p></article></body></html>")
    import gzip
    gzip.open(raw / "p.gz", "wb").write(page.encode("utf-8"))
    (cache_dir / "rss" / "labels.jsonl").write_text(json.dumps({
        "url": "https://a.example/x", "host": "a.example", "lang": "en", "kind": "article", "file": "rss/p.gz",
        "title": "Hello world", "date": None, "authors": [], "body": " ".join(f"word{i}" for i in range(120))}) + "\n")
    # the job uses the config's label/raw paths -> point the server's cache dir at this tmp data dir
    monkeypatch.setattr(srv.Handler, "cache_dir", cache_dir, raising=False)
    assert _post(url + "/api/job/evaluate", {"model": "auto"})[0] == 400          # a concrete model is required
    assert _post(url + "/api/job/evaluate", {"model": "../../evil"})[0] == 400
    code, r = _post(url + "/api/job/evaluate", {"model": "model-20261230-090000"})
    assert code == 200 and r["job"]["kind"] == "evaluate"
    import time
    for _ in range(100):
        with urllib.request.urlopen(url + "/api/job", timeout=20) as resp:
            job = json.loads(resp.read().decode("utf-8"))["job"]
        if job and job["state"] in ("done", "failed"):
            break
        time.sleep(0.2)
    assert job["state"] == "done", job
    with urllib.request.urlopen(url + "/api/status", timeout=20) as resp:
        st = json.loads(resp.read().decode("utf-8"))
    by_id = {m["id"]: m for m in st["models"]}
    ev = by_id["model-20261230-090000"]["evaluation"]
    assert ev and ev["created"] and {r_["extractor"] for r_ in ev["rows"]} == {"heuristic", "model"}
    assert all(r_["scope"] in ("all", "held-out") for r_ in ev["rows"])      # the report says which pages were trained on
    assert st["evaluation"]["id"] == "model-20261230-090000" and "body_mean_f1" in st["evaluation"]["markdown"]
    assert (tmp / "data" / "evaluations" / "model-20261230-090000.json").exists()
    assert by_id["model"]["evaluation"] is None                   # only the tested copy has a result


def test_model_file_download_is_restricted_to_installed_models(base_url):
    url, tmp = base_url
    with urllib.request.urlopen(url + "/api/models/smoke/file", timeout=20) as r:
        data = r.read()
        assert r.status == 200 and data[:2] == b"\x1f\x8b"                      # gzip model file
        assert r.headers.get("Content-Disposition") == 'attachment; filename="smoke.json.gz"'
    assert data == (tmp / "models" / "smoke.json.gz").read_bytes()
    for bad in ("nope", "..%2F..%2Fetc%2Fpasswd", "smoke.json", "model.json"):
        try:
            urllib.request.urlopen(url + f"/api/models/{bad}/file", timeout=20)
            raise AssertionError(f"{bad} should not be downloadable")
        except urllib.error.HTTPError as e:
            assert e.code == 404
