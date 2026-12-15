"""S2: 2014 multispectral images (Lazarus Project / RIT), from a public Google
Drive folder.

The folder tree is read from Drive's embedded folder view (no API key), saved
as an inventory, and every file belonging to a pilot folio is downloaded or,
in ``verify`` mode, checked in place.
"""

from __future__ import annotations

import html
import json
import logging
import re
from dataclasses import dataclass
from pathlib import PurePosixPath

from voynich_glyphs.sources.common import Context, Record, acquire
from voynich_glyphs.sources.http import FetchError, Fetcher, QuotaExceeded

log = logging.getLogger(__name__)

SOURCE = "S2"

ENTRY_RE = re.compile(
    r'<div class="flip-entry" id="entry-(?P<id>[^"]+)".*?<a href="(?P<href>[^"]+)".*?'
    r'<div class="flip-entry-title">(?P<title>.*?)</div>',
    re.S,
)
# "Voynich_001r", "Voynich_08r_PSC.tif", "Voynich_1r+MB365UV_007_F.tif", "Voynich_070v1"
FOLIO_RE = re.compile(r"^Voynich_0*(?P<num>\d+)(?P<side>[rv])(?P<part>\d*)(?=[_+.]|$)")


class IncompleteFetch(RuntimeError):
    """Some files could not be fetched in this run; the rest are recorded."""


@dataclass(frozen=True)
class DriveEntry:
    drive_id: str
    name: str
    is_folder: bool
    path: str  # folder path relative to the root, "/"-separated


def parse_listing(page: str) -> list[tuple[str, str, bool]]:
    return [
        (m["id"], html.unescape(m["title"]).strip(), "/folders/" in m["href"])
        for m in ENTRY_RE.finditer(page)
    ]


def list_tree(fetcher: Fetcher, listing_url: str, root_id: str) -> list[DriveEntry]:
    out: list[DriveEntry] = []
    stack = [(root_id, "")]
    while stack:
        folder_id, path = stack.pop()
        page = fetcher.get_text(listing_url.format(folder_id=folder_id))
        for drive_id, name, is_folder in parse_listing(page):
            out.append(DriveEntry(drive_id, name, is_folder, path))
            if is_folder:
                stack.append((drive_id, f"{path}/{name}" if path else name))
    return sorted(out, key=lambda e: (e.path, e.name))


def folio_of(name: str) -> str | None:
    m = FOLIO_RE.match(name)
    return f"f{int(m['num'])}{m['side']}{m['part']}" if m else None


def band_id(name: str) -> str | None:
    """Band identifier exactly as in a raw file name: the part after '+'."""
    stem = PurePosixPath(name).stem
    return stem.split("+", 1)[1] if "+" in stem else None


def run(ctx: Context) -> list[Record]:
    scfg = ctx.cfg["sources"]["s2"]
    previous = ctx.previous_records(SOURCE)
    wanted = {p["folio"] for p in ctx.cfg["pilot"] if p["s2"]}
    download = scfg["mode"] == "scripted"
    records: list[Record] = []
    failed: list[tuple[str, str]] = []
    quota_streak = 0

    entries = list_tree(ctx.fetcher, scfg["listing_url"], scfg["root_folder_id"])
    inv_path = ctx.raw / "s2" / "inventory.json"
    inv_path.parent.mkdir(parents=True, exist_ok=True)
    inv_path.write_text(json.dumps([e.__dict__ for e in entries], indent=1, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    log.info("S2 inventory: %d entries", len(entries))

    for e in entries:
        if e.is_folder:
            continue
        url = scfg["download_url"].format(file_id=e.drive_id)
        top = e.path.split("/", 1)[0] if e.path else ""
        if not e.path:
            if e.name not in scfg["root_files"]:
                log.warning("S2: skipping unexpected root file %s", e.name)
                continue
            key, folio, role, sub = f"s2/{e.name}", None, "documentation", ""
        else:
            if top not in scfg["folders"]:
                log.warning("S2: skipping file in unexpected folder %s/%s", e.path, e.name)
                continue
            sub = scfg["folders"][top]
            folio = folio_of(PurePosixPath(e.path).name) if "/" in e.path else folio_of(e.name)
            if folio is None:
                log.warning("S2: cannot tell the folio of %s/%s; skipped", e.path, e.name)
                continue
            if folio not in wanted:
                continue
            key, role = f"s2/{sub}/{folio}/{e.name}", sub
        if quota_streak >= scfg["quota_abort_after"]:
            failed.append((key, "not attempted: Drive quota exceeded earlier in this run"))
            continue
        try:
            sha, size, when = acquire(ctx, key=key, url=url, previous=previous,
                                      download=download, expect_attachment=True)
            quota_streak = 0
        except (FetchError, FileNotFoundError) as exc:
            log.error("S2: %s not fetched: %s", key, exc)
            failed.append((key, str(exc)))
            if isinstance(exc, QuotaExceeded):
                quota_streak += 1
                if quota_streak == scfg["quota_abort_after"]:
                    log.error("S2: %d quota refusals in a row; skipping the remaining downloads", quota_streak)
            continue
        extra = {"drive_id": e.drive_id, "drive_path": e.path, "drive_name": e.name}
        if sub == "raw_tiffs":
            extra["band_id"] = band_id(e.name)
        records.append(Record(SOURCE, key, url, sha, size, when, role=role, folio=folio,
                              item_id=e.drive_id, extra=extra))

    found = {r.folio for r in records if r.folio}
    for folio in sorted(wanted - found):
        log.error("S2: no files found for pilot folio %s", folio)
    ctx.write_records(SOURCE, records)
    missing_path = ctx.records_dir / f"{SOURCE}.missing.json"
    missing_path.write_text(json.dumps([{"key": k, "error": e} for k, e in failed], indent=1) + "\n",
                            encoding="utf-8")
    if failed:
        raise IncompleteFetch(f"S2: {len(failed)} file(s) not fetched (listed in {missing_path}); "
                              "run the S2 fetch again later")
    return records
