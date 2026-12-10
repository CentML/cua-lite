"""Host-side downloads of task files, authenticated to Hugging Face when ``HF_TOKEN`` is set.

OSWorld's task files live in a Hugging Face dataset. Many desktops fetching them at
once can exceed Hugging Face's anonymous rate limit (HTTP 429), which fails the task.
With ``HF_TOKEN`` (or ``HUGGING_FACE_HUB_TOKEN``) in the host's environment, requests
to Hugging Face carry it as a bearer token. The token stays in the host process: it
is never passed into a desktop or written to a log.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import threading
import urllib.parse
import urllib.request
from typing import IO

_HF_HOSTS = ("huggingface.co", "hf.co")


def hf_token() -> str | None:
    """The Hugging Face token from the environment, or ``None``."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    return token.strip() or None


def is_hf_url(url: str) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return any(host == h or host.endswith("." + h) for h in _HF_HOSTS)


class _AuthStaysOnHost(urllib.request.HTTPRedirectHandler):
    """Follow redirects, dropping ``Authorization`` once one leaves the original host.

    A Hugging Face file URL redirects to a signed URL on its download host, which
    needs no token and must not receive it.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and (
            urllib.parse.urlsplit(newurl).hostname
            != urllib.parse.urlsplit(req.full_url).hostname
        ):
            new.remove_header("Authorization")
        return new


def open_url(url: str, timeout: float) -> IO[bytes]:
    """``urlopen(url)``, with the Hugging Face token on Hugging Face URLs."""
    token = hf_token() if is_hf_url(url) else None
    if token is None:
        return urllib.request.urlopen(url, timeout=timeout)
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    return urllib.request.build_opener(_AuthStaysOnHost).open(request, timeout=timeout)


_cache_lock = threading.Lock()
_cache_dir: str | None = None


def fetch_cached(url: str, timeout: float) -> bytes:
    """The bytes at ``url``, fetched once per process (later calls read the local copy)."""
    global _cache_dir
    with _cache_lock:
        if _cache_dir is None:
            _cache_dir = tempfile.mkdtemp(prefix="osworld_downloads_")
    path = os.path.join(_cache_dir, hashlib.sha256(url.encode()).hexdigest())
    if os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as f:
            return f.read()
    with open_url(url, timeout) as response:
        data = response.read()
    if data:
        tmp = f"{path}.{threading.get_ident()}.tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    return data
