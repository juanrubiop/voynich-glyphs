"""L0 manifest: combine the per-source fetch records, read image properties
from the files themselves, and write the validated Parquet table."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import tifffile
from PIL import Image

from voynich_glyphs.config import Config
from voynich_glyphs.schema import load_schema, write_parquet

log = logging.getLogger(__name__)

IMAGE_EXTS = (".tif", ".tiff", ".jpg", ".jpeg", ".png")
LOSSY_TIFF_COMPRESSION = {"JPEG", "OJPEG", "JPEG2000", "JPEGXL", "WEBP", "JPEG_2000_LOSSY", "LERC"}
MAGIC = [
    (b"%PDF", "PDF"),
    (b"PK\x03\x04", "ZIP"),
    (b"<?xml", "XML"),
    (b"#=IVTFF", "IVTFF"),
]


def inspect_tiff(path: Path) -> dict[str, Any]:
    with tifffile.TiffFile(path) as tf:
        page = tf.pages[0]
        comp = page.compression.name
        icc = None
        tag = page.tags.get("InterColorProfile")
        if tag is not None:
            icc = _icc_description(bytes(tag.value))
        return {
            "format": "TIFF",
            "width": int(page.imagewidth),
            "height": int(page.imagelength),
            "samples_per_pixel": int(page.samplesperpixel),
            "bit_depth": int(page.bitspersample),
            "compression": comp,
            "lossy": comp in LOSSY_TIFF_COMPRESSION,
            "photometric": page.photometric.name,
            "icc_profile": icc,
        }


def inspect_pil(path: Path) -> dict[str, Any]:
    with Image.open(path) as im:
        bits = {"1": 1, "L": 8, "P": 8, "RGB": 8, "RGBA": 8, "CMYK": 8, "I;16": 16, "I;16B": 16, "I": 32, "F": 32}
        icc = im.info.get("icc_profile")
        return {
            "format": im.format,
            "width": im.width,
            "height": im.height,
            "samples_per_pixel": len(im.getbands()),
            "bit_depth": bits.get(im.mode),
            "compression": im.format,
            "lossy": im.format == "JPEG",
            "photometric": im.mode,
            "icc_profile": _icc_description(icc) if icc else None,
        }


def _icc_description(data: bytes) -> str | None:
    try:
        from PIL import ImageCms

        import io

        prof = ImageCms.ImageCmsProfile(io.BytesIO(data))
        return ImageCms.getProfileDescription(prof).strip() or None
    except Exception:  # noqa: BLE001 - descriptive field only
        return "unreadable"


EMPTY = dict.fromkeys(
    ["format", "width", "height", "samples_per_pixel", "bit_depth", "compression", "lossy", "photometric", "icc_profile"]
)


def inspect(path: Path) -> dict[str, Any]:
    head = path.open("rb").read(16)
    if head[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
        return inspect_tiff(path)
    if head[:3] == b"\xff\xd8\xff" or head[:8] == b"\x89PNG\r\n\x1a\n":
        return inspect_pil(path)
    out = dict(EMPTY)
    for magic, name in MAGIC:
        if head.startswith(magic):
            out["format"] = name
            return out
    if head.lstrip()[:1] in (b"{", b"["):
        out["format"] = "JSON"
    return out


def build(cfg: Config) -> Path:
    raw = cfg.path_of("raw")
    records_dir = cfg.path_of("interim") / "l0"
    schema, _ = load_schema(cfg.path_of("schemas") / "l0_sources.v1.json")
    rows = []
    for rec_file in sorted(records_dir.glob("*.records.jsonl")):
        for line in rec_file.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            r = json.loads(line)
            props = inspect(raw / r["key"])
            if r["key"].lower().endswith(IMAGE_EXTS) and props["width"] is None:
                raise ValueError(f"{r['key']} is recorded as an image but is not a readable image")
            rows.append({
                "source_id": r["source_id"],
                "key": r["key"],
                "role": r["role"],
                "folio": r["folio"],
                "item_id": r["item_id"],
                "url": r["url"],
                "sha256": r["sha256"],
                "size_bytes": r["size_bytes"],
                "pinned": r["pinned"],
                "downloaded_at": r["downloaded_at"],
                "version": r["version"],
                **props,
                "extra_json": json.dumps(r["extra"], sort_keys=True, ensure_ascii=False),
                "layer_version": cfg.layer_version("l0"),
                "config_hash": cfg.hash,
            })
    out = cfg.path_of("l0_manifest")
    table = write_parquet(rows, schema, out)
    log.info("L0 manifest: %d rows -> %s", table.num_rows, out)
    return out
