"""S1: Beinecke 2014 digitisation from Yale Digital Collections (IIIF).

Resolves the IIIF manifest, reads ``info.json`` for every pilot canvas and
downloads the least processed full-size image offered: the "Full size
original" TIFF rendering when present, else the largest IIIF size in the
preferred format.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from voynich_glyphs.sources.common import Context, Record, acquire

log = logging.getLogger(__name__)

SOURCE = "S1"


def canvas_index(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map image ID (Yale child OID) to its canvas in a IIIF v3 manifest."""
    out = {}
    for canvas in manifest["items"]:
        body = canvas["items"][0]["items"][0]["body"]
        service = body["service"][0]
        image_id = (service.get("@id") or service.get("id")).rstrip("/").rsplit("/", 1)[1]
        out[image_id] = canvas
    return out


def canvas_label(canvas: dict[str, Any]) -> str:
    label = canvas["label"]
    return next(iter(label.values()))[0]


def original_rendering(canvas: dict[str, Any]) -> dict[str, Any] | None:
    for r in canvas.get("rendering", []):
        if r.get("format") == "image/tiff":
            return r
    return None


def iiif_max(info: dict[str, Any]) -> dict[str, Any]:
    """Largest size and the formats a IIIF Image API 2 service offers."""
    profile = info.get("profile", [])
    extra = next((p for p in profile if isinstance(p, dict)), {})
    sizes = info.get("sizes", [])
    w, h = info["width"], info["height"]
    max_w = extra.get("maxWidth", info.get("maxWidth"))
    max_area = extra.get("maxArea", info.get("maxArea"))
    full_allowed = (max_w is None or max_w >= w) and (max_area is None or max_area >= w * h)
    if full_allowed:
        best = (w, h)
    else:
        best = max(((s["width"], s["height"]) for s in sizes), key=lambda s: s[0] * s[1])
    return {
        "iiif_width": w,
        "iiif_height": h,
        "iiif_max_width": best[0],
        "iiif_max_height": best[1],
        "iiif_max_area": max_area,
        "iiif_formats": extra.get("formats", []),
        "iiif_qualities": extra.get("qualities", []),
        "iiif_full_size_allowed": full_allowed,
    }


def run(ctx: Context) -> list[Record]:
    scfg = ctx.cfg["sources"]["s1"]
    previous = ctx.previous_records(SOURCE)
    records: list[Record] = []

    key = "s1/iiif/manifest.json"
    sha, size, when = acquire(ctx, key=key, url=scfg["manifest_url"], previous=previous, pin=False)
    records.append(Record(SOURCE, key, scfg["manifest_url"], sha, size, when, role="iiif_manifest", pinned=False))
    manifest = json.loads((ctx.raw / key).read_text(encoding="utf-8"))
    canvases = canvas_index(manifest)

    for page in ctx.cfg["pilot"]:
        folio, image_id = page["folio"], page["s1_image_id"]
        canvas = canvases.get(image_id)
        if canvas is None:
            raise KeyError(f"{folio}: image {image_id} is not in the IIIF manifest")
        label = canvas_label(canvas)
        if label != page["s1_label"]:
            raise ValueError(f"{folio}: canvas {image_id} is labelled {label!r}, config says {page['s1_label']!r}")

        records += fetch_canvas(ctx, scfg, canvas, image_id, folio, label, previous)

    ctx.write_records(SOURCE, records)
    return records


def fetch_canvas(ctx: Context, scfg: dict, canvas: dict, image_id: str, folio: str | None, label: str,
                 previous: dict) -> list[Record]:
    """info.json and the least processed full-size image of one canvas."""
    records = []
    info_url = f"{scfg['iiif_image_base']}/{image_id}/info.json"
    info_key = f"s1/iiif/{image_id}.info.json"
    sha, size, when = acquire(ctx, key=info_key, url=info_url, previous=previous, pin=False)
    records.append(Record(SOURCE, info_key, info_url, sha, size, when, role="iiif_info",
                          folio=folio, item_id=image_id, pinned=False))
    info = json.loads((ctx.raw / info_key).read_text(encoding="utf-8"))
    iiif = iiif_max(info)

    rendering = original_rendering(canvas)
    if rendering is not None:
        url = scfg["original_tiff_url"].format(image_id=image_id)
        kind, ext = "original_tiff", "tif"
    else:
        fmt = next(f for f in scfg["iiif_format_preference"] if f in iiif["iiif_formats"])
        size_param = "full" if iiif["iiif_full_size_allowed"] else f"{iiif['iiif_max_width']},"
        url = f"{scfg['iiif_image_base']}/{image_id}/full/{size_param}/0/default.{fmt}"
        kind, ext = f"iiif_{fmt}", fmt
    img_key = f"s1/{image_id}.{ext}"
    sha, size, when = acquire(ctx, key=img_key, url=url, previous=previous)
    records.append(Record(
        SOURCE, img_key, url, sha, size, when, role="page_image", folio=folio, item_id=image_id,
        extra={"canvas_label": label, "canvas_id": canvas["id"], "download_kind": kind,
               "canvas_width": canvas.get("width"), "canvas_height": canvas.get("height"), **iiif},
    ))
    log.info("S1 %s (%s): %s", folio or label, image_id, kind)
    return records


def run_all(ctx: Context) -> list[Record]:
    """Every canvas of the IIIF manifest (whole manuscript, covers and edges included). Folio IDs are not
    assigned here (the canvas label is kept); records are written after each canvas so an interrupted run
    resumes where it stopped."""
    scfg = ctx.cfg["sources"]["s1"]
    previous = ctx.previous_records(SOURCE)
    key = "s1/iiif/manifest.json"
    sha, size, when = acquire(ctx, key=key, url=scfg["manifest_url"], previous=previous, pin=False)
    records = [Record(SOURCE, key, scfg["manifest_url"], sha, size, when, role="iiif_manifest", pinned=False)]
    manifest = json.loads((ctx.raw / key).read_text(encoding="utf-8"))
    canvases = canvas_index(manifest)
    for n, (image_id, canvas) in enumerate(canvases.items(), 1):
        label = canvas_label(canvas)
        records += fetch_canvas(ctx, scfg, canvas, image_id, None, label, previous)
        ctx.write_records(SOURCE, records)
        log.info("S1 whole manuscript: %d of %d canvases", n, len(canvases))
    return records
