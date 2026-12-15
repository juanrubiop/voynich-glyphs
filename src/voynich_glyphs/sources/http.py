"""Polite HTTP fetching: per-host throttling, retries with backoff, resumable
downloads and SHA-256 hashing."""

from __future__ import annotations

import email.utils
import hashlib
import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import requests

log = logging.getLogger(__name__)

HASH_BLOCK = 1 << 20


class FetchError(RuntimeError):
    """A request failed after all retries, or returned unusable content."""


class QuotaExceeded(FetchError):
    """The host refuses this file for now (Google Drive per-file download
    quota). Not retried within a run; fetch again later."""


QUOTA_MARKERS = ("Quota exceeded", "Too many users have viewed or downloaded this file")


def sha256_file(path: Path, block: int = HASH_BLOCK) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(block):
            h.update(chunk)
    return h.hexdigest()


MAGIC = {
    "tiff": (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"),
    "jpeg": (b"\xff\xd8\xff",),
    "png": (b"\x89PNG\r\n\x1a\n",),
    "pdf": (b"%PDF",),
    "zip": (b"PK\x03\x04",),
}
EXT_KIND = {".tif": "tiff", ".tiff": "tiff", ".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png", ".pdf": "pdf", ".zip": "zip"}


def check_magic(path: Path, kind: str | None = None) -> None:
    """Raise FetchError unless ``path`` starts with the signature of ``kind``
    (by default inferred from the extension; unknown extensions pass)."""
    kind = kind or EXT_KIND.get(path.suffix.lower())
    if kind is None:
        return
    with path.open("rb") as fh:
        head = fh.read(8)
    if not any(head.startswith(m) for m in MAGIC[kind]):
        raise FetchError(f"{path.name}: content is not {kind} (starts with {head!r})")


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class DownloadResult:
    url: str
    final_url: str
    path: Path
    size: int
    headers: dict[str, str] = field(default_factory=dict)


class Fetcher:
    """HTTP client that spaces requests per host and retries transient errors."""

    def __init__(self, cfg: dict[str, Any], session: requests.Session | None = None):
        self.cfg = cfg
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = cfg["user_agent"]
        self._last: dict[str, float] = {}

    # -- throttling -----------------------------------------------------------
    def _interval(self, host: str) -> float:
        table = self.cfg["min_interval_s"]
        return float(table.get(host, table["default"]))

    def _wait(self, url: str) -> None:
        host = urlparse(url).hostname or ""
        last = self._last.get(host)
        if last is not None:
            delay = self._interval(host) - (time.monotonic() - last)
            if delay > 0:
                time.sleep(delay)
        self._last[host] = time.monotonic()

    def _backoff(self, attempt: int, resp: requests.Response | None) -> float:
        if resp is not None and (ra := resp.headers.get("Retry-After")):
            try:
                return min(float(ra), self.cfg["backoff_max_s"])
            except ValueError:
                when = email.utils.parsedate_to_datetime(ra)
                return min(max(0.0, when.timestamp() - time.time()), self.cfg["backoff_max_s"])
        return min(self.cfg["backoff_base_s"] * 2**attempt, self.cfg["backoff_max_s"])

    def _timeout(self) -> tuple[float, float]:
        return (self.cfg["connect_timeout_s"], self.cfg["read_timeout_s"])

    # -- requests -------------------------------------------------------------
    def _request(self, url: str, *, stream: bool = False, headers: dict | None = None):
        retry_status = set(self.cfg["retry_status"])
        last_err: Exception | None = None
        for attempt in range(self.cfg["max_retries"] + 1):
            self._wait(url)
            resp = None
            try:
                resp = self.session.get(
                    url, stream=stream, headers=headers or {}, timeout=self._timeout()
                )
                if resp.status_code in retry_status:
                    last_err = FetchError(f"HTTP {resp.status_code} for {url}")
                else:
                    resp.raise_for_status()
                    return resp
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_err = exc
            except requests.HTTPError as exc:
                raise FetchError(str(exc)) from exc
            wait = self._backoff(attempt, resp)
            if resp is not None:
                resp.close()
            log.warning("retry %d for %s in %.0fs (%s)", attempt + 1, url, wait, last_err)
            time.sleep(wait)
        raise FetchError(f"giving up on {url}: {last_err}")

    def get_bytes(self, url: str) -> bytes:
        return self._request(url).content

    def get_json(self, url: str) -> Any:
        return self._request(url).json()

    def get_text(self, url: str) -> str:
        return self._request(url).text

    def download(
        self,
        url: str,
        dest: Path,
        *,
        expect_attachment: bool = False,
        validate: Callable[[Path], None] | None = None,
    ) -> DownloadResult:
        """Download ``url`` to ``dest``, resuming from ``dest.part`` if present.

        ``expect_attachment`` rejects responses without a Content-Disposition
        header (Google Drive answers quota and warning pages with HTML).
        Empty bodies are always rejected; ``validate`` (default: file signature
        matching the extension) runs on the complete file before it is moved
        into place. Rejected content is discarded and the request retried.
        """
        validate = validate or (lambda p: check_magic(p, EXT_KIND.get(dest.suffix.lower())))
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        for attempt in range(self.cfg["max_retries"] + 1):
            offset = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            resp = self._request(url, stream=True, headers=headers)
            try:
                if expect_attachment and "content-disposition" not in resp.headers:
                    body = resp.raw.read(65536, decode_content=True).decode("utf-8", "replace")
                    if any(m in body for m in QUOTA_MARKERS):
                        raise QuotaExceeded(f"download quota exceeded for {url}; try again later")
                    raise FetchError(
                        f"no attachment in response for {url} "
                        f"(content-type {resp.headers.get('content-type')})"
                    )
                if offset and resp.status_code == 206:
                    total = int(resp.headers["Content-Range"].rsplit("/", 1)[1])
                    mode = "ab"
                else:
                    offset = 0
                    total = int(resp.headers["Content-Length"]) if "Content-Length" in resp.headers else None
                    mode = "wb"
                with part.open(mode) as fh:
                    for chunk in resp.iter_content(self.cfg["chunk_bytes"]):
                        fh.write(chunk)
                size = part.stat().st_size
                if total is not None and size != total:
                    raise FetchError(f"incomplete download of {url}: {size} of {total} bytes")
                if size == 0:
                    part.unlink()
                    raise FetchError(f"empty response body for {url}")
                try:
                    validate(part)
                except FetchError:
                    part.unlink()
                    raise
                part.replace(dest)
                keep = ("content-type", "content-disposition", "etag", "last-modified", "x-goog-hash")
                return DownloadResult(
                    url=url,
                    final_url=resp.url,
                    path=dest,
                    size=size,
                    headers={k: v for k, v in resp.headers.items() if k.lower() in keep},
                )
            except QuotaExceeded:
                raise
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError, FetchError) as exc:
                if attempt >= self.cfg["max_retries"]:
                    raise FetchError(f"giving up on {url}: {exc}") from exc
                wait = self._backoff(attempt, None)
                log.warning("download retry %d for %s in %.0fs (%s)", attempt + 1, url, wait, exc)
                time.sleep(wait)
            finally:
                resp.close()
        raise FetchError(f"giving up on {url}")
