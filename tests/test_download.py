"""Downloader: verification, resume and failure handling (no network: requests is faked)."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import requests

from llm.download import DownloadError, download_file

PAYLOAD = b"0123456789" * 1000
SHA = hashlib.sha256(PAYLOAD).hexdigest()


class FakeResponse:
    def __init__(self, status: int, body: bytes, fail_after: int | None = None) -> None:
        self.status_code = status
        self.headers = {"Content-Length": str(len(body))}
        self._body = body
        self._fail_after = fail_after

    def iter_content(self, chunk_size: int) -> Iterator[bytes]:
        sent = 0
        for i in range(0, len(self._body), 1000):
            if self._fail_after is not None and sent >= self._fail_after:
                raise requests.ConnectionError("connection reset")
            chunk = self._body[i : i + 1000]
            sent += len(chunk)
            yield chunk

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class FakeServer:
    """Serves PAYLOAD, honouring Range headers unless ``ignore_range`` is set."""

    def __init__(self, *, ignore_range: bool = False, fail_after: int | None = None) -> None:
        self.ignore_range = ignore_range
        self.fail_after = fail_after
        self.requests: list[dict[str, str]] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        headers: dict[str, str] = kwargs.get("headers", {})
        self.requests.append(headers)
        fail_after, self.fail_after = self.fail_after, None  # only the first request fails
        if "Range" in headers and not self.ignore_range:
            start = int(headers["Range"].removeprefix("bytes=").rstrip("-"))
            return FakeResponse(206, PAYLOAD[start:], fail_after)
        return FakeResponse(200, PAYLOAD, fail_after)


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> FakeServer:
    fake = FakeServer()
    monkeypatch.setattr("llm.download.requests.get", fake.get)
    return fake


def test_downloads_and_verifies(server: FakeServer, tmp_path: Path) -> None:
    dest = download_file(
        "https://x/f",
        tmp_path / "f.bin",
        expected_size=len(PAYLOAD),
        expected_sha256=SHA,
        progress=False,
    )
    assert dest.read_bytes() == PAYLOAD
    assert not (tmp_path / "f.bin.part").exists()


def test_existing_verified_file_is_not_downloaded_again(server: FakeServer, tmp_path: Path) -> None:
    (tmp_path / "f.bin").write_bytes(PAYLOAD)
    download_file("https://x/f", tmp_path / "f.bin", expected_sha256=SHA, progress=False)
    assert server.requests == []


def test_corrupt_existing_file_is_replaced(server: FakeServer, tmp_path: Path) -> None:
    (tmp_path / "f.bin").write_bytes(b"truncated")
    download_file("https://x/f", tmp_path / "f.bin", expected_sha256=SHA, progress=False)
    assert (tmp_path / "f.bin").read_bytes() == PAYLOAD


def test_interrupted_download_raises_then_resumes(server: FakeServer, tmp_path: Path) -> None:
    server.fail_after = 3000
    dest = tmp_path / "f.bin"
    with pytest.raises(DownloadError, match="resume"):
        download_file("https://x/f", dest, expected_sha256=SHA, progress=False)
    assert not dest.exists()  # never a partial file at the destination
    assert (tmp_path / "f.bin.part").stat().st_size == 3000

    download_file("https://x/f", dest, expected_sha256=SHA, progress=False)
    assert server.requests[-1]["Range"] == "bytes=3000-"
    assert dest.read_bytes() == PAYLOAD


def test_server_ignoring_range_restarts_cleanly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake = FakeServer(ignore_range=True)
    monkeypatch.setattr("llm.download.requests.get", fake.get)
    (tmp_path / "f.bin.part").write_bytes(PAYLOAD[:500])
    download_file("https://x/f", tmp_path / "f.bin", expected_sha256=SHA, progress=False)
    assert (tmp_path / "f.bin").read_bytes() == PAYLOAD


def test_checksum_mismatch_raises_and_discards(server: FakeServer, tmp_path: Path) -> None:
    with pytest.raises(DownloadError, match="SHA-256 mismatch"):
        download_file("https://x/f", tmp_path / "f.bin", expected_sha256="0" * 64, progress=False)
    assert not (tmp_path / "f.bin").exists()
    assert not (tmp_path / "f.bin.part").exists()


def test_http_error_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("llm.download.requests.get", lambda *a, **k: FakeResponse(404, b""))
    with pytest.raises(DownloadError, match="404"):
        download_file("https://x/f", tmp_path / "f.bin", progress=False)
