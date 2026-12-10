"""``DockerProvisioner.run`` stops a ``docker run`` it gives up on.

A ``docker`` on PATH that is a wrapper may still be starting the container when
the run times out. If it is left running it finishes the start after the caller's
``docker rm -f`` found nothing, and that container is never removed.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from lite.gym.sandbox.exec_stdio import client
from lite.gym.sandbox.exec_stdio.client import DockerProvisioner, docker_run_timeout


def _fake_docker(bin_dir: Path, marker: Path, *, ignore_term: bool = False) -> None:
    """A ``docker`` that never returns; on SIGTERM it records it and exits, as a wrapper
    that stops what it started would (or, with ``ignore_term``, keeps running)."""
    on_term = "" if ignore_term else f'touch "{marker}"; exit 143'
    script = bin_dir / "docker"
    script.write_text(f"#!/bin/sh\ntrap '{on_term}' TERM\nwhile :; do sleep 0.1; done\n")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)


@pytest.mark.asyncio
async def test_timed_out_docker_run_is_terminated(tmp_path, monkeypatch):
    marker = tmp_path / "terminated"
    _fake_docker(tmp_path, marker)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    prov = DockerProvisioner("lite-test", {}, image="img", run_timeout=0.5)
    with pytest.raises(TimeoutError):
        await prov.run()
    assert marker.exists()


@pytest.mark.asyncio
async def test_docker_run_that_ignores_sigterm_is_killed(tmp_path, monkeypatch):
    _fake_docker(tmp_path, tmp_path / "unused", ignore_term=True)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(client, "_DOCKER_RUN_TERM_GRACE", 0.5)
    prov = DockerProvisioner("lite-test", {}, image="img", run_timeout=0.5)
    with pytest.raises(TimeoutError):
        await prov.run()


def test_docker_run_timeout_from_env(monkeypatch):
    monkeypatch.delenv("LITE_DOCKER_RUN_TIMEOUT_S", raising=False)
    assert docker_run_timeout() == client.DEFAULT_DOCKER_RUN_TIMEOUT == 60.0
    assert DockerProvisioner("n", {}, image="img")._run_timeout == 60.0
    monkeypatch.setenv("LITE_DOCKER_RUN_TIMEOUT_S", "210")
    assert docker_run_timeout() == 210.0
    assert DockerProvisioner("n", {}, image="img")._run_timeout == 210.0
    for bad in ("abc", "0", "-5"):
        monkeypatch.setenv("LITE_DOCKER_RUN_TIMEOUT_S", bad)
        with pytest.raises(ValueError):
            docker_run_timeout()
