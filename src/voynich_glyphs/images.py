"""Loading pinned page images, checked against the L0 manifest."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tifffile

from voynich_glyphs.config import Config
from voynich_glyphs.sources.http import sha256_file


class L0Mismatch(RuntimeError):
    pass


@lru_cache(maxsize=4)
def _l0(path: str) -> dict[str, str]:
    t = pq.read_table(path, columns=["key", "sha256"]).to_pylist()
    return {r["key"]: r["sha256"] for r in t}


def l0_sha(cfg: Config) -> dict[str, str]:
    return _l0(str(cfg.path_of("l0_manifest")))


def checked_path(cfg: Config, key: str) -> Path:
    """Path of an L0 file after verifying its checksum against the manifest."""
    l0 = l0_sha(cfg)
    if key not in l0:
        raise L0Mismatch(f"{key} is not in the L0 manifest")
    path = cfg.path_of("raw") / key
    sha = sha256_file(path)
    if sha != l0[key]:
        raise L0Mismatch(f"{key}: sha256 {sha} does not match L0 {l0[key]}")
    return path


def s1_key(cfg: Config, folio: str) -> str:
    for p in cfg["pilot"]:
        if p["folio"] == folio:
            return f"s1/{p['s1_image_id']}.tif"
    raise KeyError(folio)


def load_s1(cfg: Config, folio: str) -> np.ndarray:
    """S1 page image (H x W x 3, uint8, sRGB) in the S1 pixel frame (SPEC section 6)."""
    img = tifffile.imread(checked_path(cfg, s1_key(cfg, folio)))
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError(f"{folio}: unexpected S1 image {img.shape} {img.dtype}")
    return img
