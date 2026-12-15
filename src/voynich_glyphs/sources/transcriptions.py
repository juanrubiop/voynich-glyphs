"""Transcriptions (ZL, GC, RF, IT) and format documents from voynich.nu."""

from __future__ import annotations

import logging
from pathlib import PurePosixPath

from voynich_glyphs.sources.common import Context, Record, acquire

log = logging.getLogger(__name__)

SOURCE = "transcriptions"
IVTFF_MAGIC = "#=IVTFF"


def ivtff_header(path) -> str | None:
    with path.open(encoding="latin-1") as fh:
        for line in fh:
            if line.startswith(IVTFF_MAGIC):
                return line.strip()
            if line.strip() and not line.startswith("#"):
                return None
    return None


def run(ctx: Context) -> list[Record]:
    tcfg = ctx.cfg["sources"]["transcriptions"]
    previous = ctx.previous_records(SOURCE)
    records: list[Record] = []
    for f in tcfg["files"]:
        url = tcfg["base_url"] + f["path"]
        key = f"transcriptions/{PurePosixPath(f['path']).name}"
        sha, size, when = acquire(ctx, key=key, url=url, previous=previous)
        header = ivtff_header(ctx.raw / key)
        if header is None:
            log.warning("%s has no IVTFF header line", key)
        records.append(Record(SOURCE, key, url, sha, size, when, role="transcription", item_id=f["id"],
                              version=f["version"], extra={"alphabet": f["alphabet"], "ivtff_header": header}))
    for d in tcfg["docs"]:
        url = tcfg["base_url"] + d["path"]
        key = f"docs/{PurePosixPath(d['path']).name}"
        sha, size, when = acquire(ctx, key=key, url=url, previous=previous)
        records.append(Record(SOURCE, key, url, sha, size, when, role="documentation", item_id=d["id"]))
    ctx.write_records(SOURCE, records)
    return records
