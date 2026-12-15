"""Word boxes: the voynichese.com enhanced transcription (one XML per folio).

The zip is downloaded and pinned; the pilot folios' XML members are copied out
by name (no blanket extraction) and recorded with their own checksums.
"""

from __future__ import annotations

import logging
import zipfile

from voynich_glyphs.sources.common import Context, Record, acquire
from voynich_glyphs.sources.http import sha256_file

log = logging.getLogger(__name__)

SOURCE = "boxes"


def run(ctx: Context) -> list[Record]:
    bcfg = ctx.cfg["sources"]["boxes"]
    previous = ctx.previous_records(SOURCE)
    url = bcfg["primary_url"]
    zkey = "boxes/voynichese_data.zip"
    sha, size, when = acquire(ctx, key=zkey, url=url, previous=previous)
    records = [Record(SOURCE, zkey, url, sha, size, when, role="box_archive",
                      extra={"licence": bcfg["licence"]})]

    out_dir = ctx.raw / "boxes" / "voynichese"
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ctx.raw / zkey) as zf:
        names = set(zf.namelist())
        for folio in ctx.cfg.pilot_folios:
            folio = ctx.cfg.box_folio(folio)
            member = bcfg["member"].format(folio=folio)
            if member not in names:
                log.warning("boxes: no %s in the archive", member)
                continue
            key = f"boxes/voynichese/{folio}.xml"
            dest = ctx.raw / key
            dest.write_bytes(zf.read(member))
            msha = sha256_file(dest)
            pin = ctx.pins.get(key)
            if pin is None:
                ctx.pins.add(key, msha, dest.stat().st_size, f"{url}#{member}")
            elif pin["sha256"] != msha:
                raise RuntimeError(f"{key} does not match its pin")
            records.append(Record(SOURCE, key, f"{url}#{member}", msha, dest.stat().st_size, when,
                                  role="word_boxes", folio=folio, item_id=member,
                                  extra={"licence": bcfg["licence"], "archive_sha256": sha}))
    ctx.write_records(SOURCE, records)
    return records
