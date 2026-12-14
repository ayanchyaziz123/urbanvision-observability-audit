"""Unit tests for config, ledger and the resumable HTTP downloader (local test server)."""
from __future__ import annotations

import http.server
import threading

import pytest

from src.utils.config import load_config, study_counties, year_range
from src.utils.http import DownloadError, download_file, get_json, redact
from src.utils.ledger import Ledger

PAYLOAD = bytes(range(256)) * 400  # 102,400 bytes


class _Handler(http.server.BaseHTTPRequestHandler):
    fail_first = {"count": 0}

    def log_message(self, *a):  # silence
        pass

    def do_GET(self):  # noqa: N802
        if self.path.startswith("/flaky") and self.fail_first["count"] < 2:
            self.fail_first["count"] += 1
            self.send_response(503)
            self.end_headers()
            return
        if self.path.startswith("/json"):
            body = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.startswith("/missing"):
            self.send_response(404)
            self.end_headers()
            return
        rng = self.headers.get("Range")
        start = int(rng.split("=")[1].split("-")[0]) if rng else 0
        body = PAYLOAD[start:]
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture(scope="module")
def server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_config_overrides_and_counties():
    c = load_config(overrides=["time.imagery_years=[2019, 2020]", "study_area.include_staten_island=false"])
    assert c["time"]["imagery_years"] == [2019, 2020]
    assert "085" not in study_counties(c)
    c2 = load_config(overrides=["study_area.include_staten_island=true"])
    assert "085" in study_counties(c2)
    assert year_range([2018, 2020]) == [2018, 2019, 2020]


def test_download_complete(server, tmp_path):
    dest = download_file(f"{server}/file.bin", tmp_path / "f.bin", backoff=0.01)
    assert dest.read_bytes() == PAYLOAD
    assert not (tmp_path / "f.bin.part").exists()


def test_download_resumes_partial(server, tmp_path):
    part = tmp_path / "r.bin.part"
    part.write_bytes(PAYLOAD[:40_000])           # simulate an interrupted transfer
    dest = download_file(f"{server}/file.bin", tmp_path / "r.bin", backoff=0.01)
    assert dest.read_bytes() == PAYLOAD


def test_download_retries_transient_errors(server, tmp_path):
    _Handler.fail_first["count"] = 0
    dest = download_file(f"{server}/flaky", tmp_path / "x.bin", backoff=0.01, max_attempts=4)
    assert dest.read_bytes() == PAYLOAD


def test_download_does_not_retry_404(server, tmp_path):
    with pytest.raises(DownloadError):
        download_file(f"{server}/missing", tmp_path / "m.bin", backoff=0.01)


def test_get_json(server):
    assert get_json(f"{server}/json") == {"ok": True}


def test_redact_hides_credentials():
    out = redact("https://api.census.gov/data/2020/acs/acs5?get=NAME&key=SECRET123")
    assert "SECRET123" not in out and "REDACTED" in out


def test_ledger_resume_and_truncated_line(tmp_path):
    p = tmp_path / "l.jsonl"
    f = tmp_path / "out.txt"
    f.write_text("x")
    led = Ledger(p)
    led.mark_done("a", f)
    led.mark_failed("b", "boom")
    with open(p, "a") as fh:
        fh.write('{"key": "c", "sta')       # truncated write from a killed run
    led2 = Ledger(p)
    assert led2.is_done("a") and not led2.is_done("b") and not led2.is_done("c")
    f.unlink()
    assert not Ledger(p).is_done("a")      # output deleted -> redo
