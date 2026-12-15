"""Use a checksummed registered UV band as a locator for faint S1 writing."""

from __future__ import annotations

import numpy as np

from voynich_glyphs.images import checked_path
from voynich_glyphs.ink.run import _resample
from voynich_glyphs.registration.transforms import S2PageTransform
from voynich_glyphs.sources.http import sha256_file


def uv_locator(cfg, frame, shape, spec):
    if cfg.page(frame)["s1_image_id"] != spec["s1_image_id"]:
        raise ValueError(f"{frame}: UV locator belongs to a different S1 frame")
    registration = cfg.path_of("s2_registration")
    for table in ("s2_images", "s2_pages", "s2_tiles"):
        if sha256_file(registration / f"{table}.parquet") != spec["transform_sha256"][table]:
            raise ValueError(f"{frame}: UV locator registration differs from the {table} pin")
    key = spec["key"]
    if sha256_file(checked_path(cfg, key)) != spec["sha256"]:
        raise ValueError(f"{frame}: UV band differs from the locator pin")
    transform = S2PageTransform.load(cfg, frame)
    row = transform.images[key]
    if row["kind"] != "raw_band" or not row["confident"]:
        raise ValueError(f"{frame}: missing a confident registration for the requested band")
    band, valid, _ = _resample(cfg, transform, row, shape)
    return band, valid


def locator_rgb(band, valid, tile, percentiles):
    x, y, xx, yy = tile
    if not valid[y:yy, x:xx].all():
        raise ValueError("UV locator has incomplete coverage of the target S1 window")
    lo, hi = np.percentile(band[y:yy, x:xx], percentiles)
    if lo >= hi:
        raise ValueError("no tonal range in UV locator")
    gray = (np.clip((band - lo) / (hi - lo), 0, 1)*255).astype(np.uint8)
    return np.broadcast_to(gray[:, :, None], (*gray.shape, 3))
