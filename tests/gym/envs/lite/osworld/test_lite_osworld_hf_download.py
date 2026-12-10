"""Task-file downloads use HF_TOKEN for Hugging Face URLs, on the host only."""

from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from lite.gym.envs.lite.osworld.src.utils import dispatch, download


class _Server:
    """Two local hosts: ``127.0.0.1`` redirects to ``localhost``; both record Authorization."""

    def __init__(self):
        seen = self.seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                host = self.headers.get("Host", "").split(":")[0]
                seen.append((host, self.headers.get("Authorization")))
                if self.path == "/redirect":
                    self.send_response(302)
                    self.send_header("Location", f"http://localhost:{self.server.server_port}/file")
                    self.end_headers()
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"payload")

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_port
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


@pytest.fixture
def server():
    s = _Server()
    yield s
    s.close()


def test_hf_urls_and_token(monkeypatch):
    assert download.is_hf_url("https://huggingface.co/datasets/x/resolve/main/a.png")
    assert download.is_hf_url("https://cas-bridge.xethub.hf.co/x")
    assert not download.is_hf_url("https://example.com/huggingface.co/a")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    assert download.hf_token() is None
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", " hf_abc \n")
    assert download.hf_token() == "hf_abc"


def test_token_sent_only_to_the_first_host(server, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    monkeypatch.setattr(download, "is_hf_url", lambda url: True)
    with download.open_url(f"http://127.0.0.1:{server.port}/redirect", 5) as r:
        assert r.read() == b"payload"
    assert server.seen == [("127.0.0.1", "Bearer hf_secret"), ("localhost", None)]


def test_no_token_without_hf_url(server, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    with download.open_url(f"http://127.0.0.1:{server.port}/file", 5) as r:
        assert r.read() == b"payload"
    assert server.seen == [("127.0.0.1", None)]


def test_fetch_cached_fetches_once(server, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    monkeypatch.setattr(download, "is_hf_url", lambda url: True)
    url = f"http://127.0.0.1:{server.port}/file"
    assert download.fetch_cached(url, 5) == b"payload"
    assert download.fetch_cached(url, 5) == b"payload"
    assert len(server.seen) == 1


class _Interface:
    def __init__(self):
        self.commands, self.files = [], {}

    async def run_command(self, command):
        self.commands.append(command)

    async def write_bytes(self, path, data):
        self.files[path] = data


class _Computer:
    def __init__(self):
        self.interface = _Interface()


async def test_preload_places_the_file_in_the_desktop_cache(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    monkeypatch.setattr(dispatch, "fetch_cached", lambda url, timeout: b"payload")
    computer = _Computer()
    await dispatch._preload_hf_file(
        computer, "https://huggingface.co/a.png", "/tmp/osworld_cache/x_a.png"
    )
    assert computer.interface.files == {"/tmp/osworld_cache/x_a.png": b"payload"}
    assert "hf_secret" not in " ".join(computer.interface.commands)


async def test_preload_skipped_without_token_or_on_failure(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    computer = _Computer()
    await dispatch._preload_hf_file(computer, "https://huggingface.co/a.png", "/tmp/c")
    assert computer.interface.files == {} and computer.interface.commands == []

    monkeypatch.setenv("HF_TOKEN", "hf_secret")

    def boom(url, timeout):
        raise OSError("HTTP Error 429: Too Many Requests")

    monkeypatch.setattr(dispatch, "fetch_cached", boom)
    await dispatch._preload_hf_file(computer, "https://huggingface.co/a.png", "/tmp/c")
    assert computer.interface.files == {}
