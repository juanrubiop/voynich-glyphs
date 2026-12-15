"""Reference tools from voynich.nu: IVTT and bitrans C sources, rule files and manuals.

They are the test oracles for the IVTFF parser and the alphabet conversion (SPEC 3.2). Sources are pinned
like any other input; compiling them is a separate step (``voynich_glyphs.ivtff.reftools``).
"""

from __future__ import annotations

import logging
from pathlib import PurePosixPath

from voynich_glyphs.sources.common import Context, Record, acquire
from voynich_glyphs.sources.http import FetchError

log = logging.getLogger(__name__)

SOURCE = "reftools"
HTML_PREFIXES = (b"<!doctype", b"<html")


def _not_html(path) -> None:
    with path.open("rb") as fh:
        head = fh.read(64).lstrip().lower()
    if head.startswith(HTML_PREFIXES):
        raise FetchError(f"{path.name}: got an HTML page instead of the file")


def run(ctx: Context) -> list[Record]:
    tcfg = ctx.cfg["sources"]["reftools"]
    previous = ctx.previous_records(SOURCE)
    records: list[Record] = []
    for f in tcfg["files"]:
        url = tcfg["base_url"] + f["path"]
        key = f"reftools/{PurePosixPath(f['path']).name}"
        sha, size, when = acquire(ctx, key=key, url=url, previous=previous)
        _not_html(ctx.raw / key)
        records.append(Record(SOURCE, key, url, sha, size, when, role=f["role"], item_id=f["id"]))
    ctx.write_records(SOURCE, records)
    return records
