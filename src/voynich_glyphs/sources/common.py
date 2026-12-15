"""Shared pieces of the fetchers: checksum pins, fetch records and the
fetch-or-verify routine every source uses."""

from __future__ import annotations

import fcntl
import json
import logging
import shutil
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from voynich_glyphs.config import Config
from voynich_glyphs.sources.http import EXT_KIND, FetchError, Fetcher, check_magic, sha256_file, utc_now

log = logging.getLogger(__name__)


class ChecksumMismatch(RuntimeError):
    """A file's SHA-256 differs from its committed pin."""


class Pins:
    """Committed SHA-256 pins (``manifest/sources.lock.json``).

    Keys are paths relative to ``data/raw``. A file without a pin is pinned on
    first acquisition; afterwards every copy must match. Saves happen at once,
    under a file lock, merged with what is on disk, so concurrent fetchers
    (e.g. S1 and S2 in separate processes) do not overwrite each other.
    """

    def __init__(self, path: Path):
        self.path = path
        self.entries: dict[str, dict[str, Any]] = self._read()

    def _read(self) -> dict[str, dict[str, Any]]:
        if not self.path.exists():
            return {}
        return json.loads(self.path.read_text(encoding="utf-8"))["files"]

    def get(self, key: str) -> dict[str, Any] | None:
        return self.entries.get(key)

    def add(self, key: str, sha256: str, size: int, url: str) -> None:
        self._update({key: {"sha256": sha256, "size": size, "url": url}}, [])

    def remove(self, key: str) -> bool:
        present = key in self._read() or key in self.entries
        self._update({}, [key])
        return present

    def _update(self, add: dict[str, dict[str, Any]], drop: list[str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock = self.path.with_name(self.path.name + ".lock")
        with lock.open("w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            entries = self._read()
            entries.update(add)
            for k in drop:
                entries.pop(k, None)
            doc = {
                "description": "SHA-256 pins for source files under data/raw. Written by "
                "voynich_glyphs.sources; do not edit by hand.",
                "files": dict(sorted(entries.items())),
            }
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            tmp.replace(self.path)
            self.entries = entries

    def save(self) -> None:
        """Kept for callers; every change is already on disk."""


@dataclass
class Record:
    """One acquired file, as written to the per-source records file."""

    source_id: str
    key: str
    url: str
    sha256: str
    size_bytes: int
    downloaded_at: str
    role: str
    folio: str | None = None
    item_id: str | None = None
    version: str | None = None
    pinned: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


class Context:
    """Everything a fetcher needs: config, HTTP client, pins, output paths."""

    def __init__(self, cfg: Config, fetcher: Fetcher | None = None):
        self.cfg = cfg
        self.fetcher = fetcher or Fetcher(cfg["fetch"])
        self.raw = cfg.path_of("raw")
        self.pins = Pins(cfg.path_of("pins"))
        self.records_dir = cfg.path_of("interim") / "l0"
        self.records_dir.mkdir(parents=True, exist_ok=True)

    def previous_records(self, source: str) -> dict[str, dict[str, Any]]:
        path = self.records_dir / f"{source}.records.jsonl"
        if not path.exists():
            return {}
        rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
        return {r["key"]: r for r in rows}

    def write_records(self, source: str, records: list[Record]) -> Path:
        path = self.records_dir / f"{source}.records.jsonl"
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for r in sorted(records, key=lambda r: r.key):
                fh.write(json.dumps(asdict(r), ensure_ascii=False, sort_keys=True) + "\n")
        tmp.replace(path)
        self.pins.save()
        return path


def _mtime_iso(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds")


def acquire(
    ctx: Context,
    *,
    key: str,
    url: str,
    previous: dict[str, dict[str, Any]],
    pin: bool = True,
    download: bool = True,
    expect_attachment: bool = False,
) -> tuple[str, int, str]:
    """Make sure ``data/raw/<key>`` exists and matches its pin.

    Downloads the file if it is missing (and ``download`` is true), verifies it
    against the pin, pins it if it has none. Returns (sha256, size,
    downloaded_at). Unpinned files (``pin=False``, e.g. dynamic metadata such
    as IIIF manifests) are always re-downloaded and only hashed.
    """
    dest = ctx.raw / key
    expected = ctx.pins.get(key) if pin else None

    if dest.exists() and pin:
        try:
            if dest.stat().st_size == 0:
                raise FetchError(f"{key} is empty")
            check_magic(dest, EXT_KIND.get(dest.suffix.lower()))
        except FetchError as exc:
            if expected is not None:
                raise ChecksumMismatch(f"{key}: pinned file is invalid ({exc}); remove the pin and refetch") from exc
            log.warning("%s; discarding and fetching again", exc)
            dest.unlink()
    if dest.exists() and pin:
        sha = sha256_file(dest)
        if expected is None or sha == expected["sha256"]:
            if expected is None:
                ctx.pins.add(key, sha, dest.stat().st_size, url)
                log.info("pinned existing %s", key)
            when = previous.get(key, {}).get("downloaded_at") or _mtime_iso(dest)
            return sha, dest.stat().st_size, when
        aside = dest.with_name(f"{dest.name}.mismatch-{datetime.now(UTC):%Y%m%dT%H%M%S}")
        shutil.move(dest, aside)
        log.warning("%s does not match its pin; moved to %s, fetching again", key, aside.name)

    if not download:
        raise FileNotFoundError(f"{dest} is missing (verify mode: place it by hand)")

    log.info("downloading %s", key)
    result = ctx.fetcher.download(url, dest, expect_attachment=expect_attachment)
    when = utc_now()
    sha = sha256_file(dest)
    if expected is not None and sha != expected["sha256"]:
        aside = dest.with_name(f"{dest.name}.mismatch-{datetime.now(UTC):%Y%m%dT%H%M%S}")
        shutil.move(dest, aside)
        raise ChecksumMismatch(
            f"{key}: downloaded file has SHA-256 {sha}, pin is {expected['sha256']} "
            f"(kept as {aside.name}); the upstream file changed or the transfer is corrupt"
        )
    if pin and expected is None:
        ctx.pins.add(key, sha, result.size, url)
    return sha, result.size, when
