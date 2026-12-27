"""Verified, resumable file downloads.

The book's ``gpt_download.py`` printed errors instead of raising them, so an
interrupted download looked like success; that is how a truncated checkpoint ended
up committed in ``06_finetuning_classification/gpt2``. This module never leaves a
partial file at the destination:

* data streams into ``<dest>.part`` and is resumed with an HTTP ``Range`` request;
* size and (when known) SHA-256 are verified before an atomic rename;
* any failure raises :class:`DownloadError`.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)

_CHUNK = 1 << 20  # 1 MiB
_USER_AGENT = "llm-from-scratch-downloader"


class DownloadError(RuntimeError):
    """A download failed or produced a file that does not verify."""


@dataclass(frozen=True, slots=True)
class RemoteFileInfo:
    """Size and SHA-256 advertised by the server, when available."""

    size: int | None
    sha256: str | None


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def remote_file_info(url: str, timeout: float = 30.0) -> RemoteFileInfo:
    """Ask the server for the file's size and checksum without downloading it.

    Hugging Face answers a ``HEAD`` on a ``/resolve/`` URL with ``X-Linked-Size`` and
    ``X-Linked-ETag`` (the SHA-256 of LFS files) before redirecting to its CDN.
    """
    try:
        response = requests.head(
            url, allow_redirects=False, timeout=timeout, headers={"User-Agent": _USER_AGENT}
        )
    except requests.RequestException as exc:
        raise DownloadError(f"Could not reach {url}: {exc}") from exc
    if response.status_code >= 400:
        raise DownloadError(f"HEAD {url} returned HTTP {response.status_code}")

    size_header = response.headers.get("X-Linked-Size") or (
        response.headers.get("Content-Length") if response.status_code == 200 else None
    )
    etag = (response.headers.get("X-Linked-ETag") or "").strip('"')
    sha256 = (
        etag.lower()
        if len(etag) == 64 and all(c in "0123456789abcdefABCDEF" for c in etag)
        else None
    )
    return RemoteFileInfo(size=int(size_header) if size_header else None, sha256=sha256)


def _verify(path: Path, expected_size: int | None, expected_sha256: str | None) -> None:
    actual_size = path.stat().st_size
    if expected_size is not None and actual_size != expected_size:
        raise DownloadError(f"{path}: expected {expected_size} bytes, got {actual_size}")
    if expected_sha256 is not None:
        actual = sha256_of(path)
        if actual != expected_sha256.lower():
            raise DownloadError(
                f"{path}: SHA-256 mismatch (expected {expected_sha256}, got {actual})"
            )


def download_file(
    url: str,
    dest: str | Path,
    *,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    timeout: float = 60.0,
    progress: bool = True,
) -> Path:
    """Download ``url`` to ``dest`` and verify it.

    If ``dest`` already exists and verifies, nothing is downloaded. If a previous
    attempt left ``dest.part``, the download resumes from where it stopped.

    Args:
        url: Source URL.
        dest: Destination path; parent directories are created.
        expected_size: Required size in bytes, if known.
        expected_sha256: Required hex SHA-256, if known.
        timeout: Per-request connect/read timeout in seconds.
        progress: Show a progress bar.

    Returns:
        The verified destination path.

    Raises:
        DownloadError: On network errors, HTTP errors or verification failure.
    """
    dest = Path(dest)
    if dest.exists():
        try:
            _verify(dest, expected_size, expected_sha256)
        except DownloadError:
            logger.warning("Existing %s failed verification; downloading again", dest)
            dest.unlink()
        else:
            logger.info("Already downloaded and verified: %s", dest)
            return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    offset = part.stat().st_size if part.exists() else 0
    if expected_size is not None and offset > expected_size:
        part.unlink()
        offset = 0

    headers = {"User-Agent": _USER_AGENT}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    try:
        with requests.get(url, stream=True, timeout=timeout, headers=headers) as response:
            if offset and response.status_code == 200:
                offset = 0  # server ignored the Range header: start over
            elif offset and response.status_code == 416:
                pass  # requested range not satisfiable: .part is probably complete
            elif response.status_code >= 400:
                raise DownloadError(f"GET {url} returned HTTP {response.status_code}")

            if response.status_code != 416:
                total = expected_size
                if total is None and "Content-Length" in response.headers:
                    total = offset + int(response.headers["Content-Length"])
                with (
                    part.open("ab" if offset else "wb") as f,
                    tqdm(
                        total=total,
                        initial=offset,
                        unit="B",
                        unit_scale=True,
                        desc=dest.name,
                        disable=not progress,
                    ) as bar,
                ):
                    for chunk in response.iter_content(chunk_size=_CHUNK):
                        f.write(chunk)
                        bar.update(len(chunk))
    except requests.RequestException as exc:
        raise DownloadError(
            f"Download of {url} interrupted ({exc}); run again to resume from {part}"
        ) from exc

    try:
        _verify(part, expected_size, expected_sha256)
    except DownloadError:
        part.unlink(missing_ok=True)  # corrupt: do not resume from it
        raise
    os.replace(part, dest)
    logger.info("Downloaded %s", dest)
    return dest
