"""Stored L1 transforms, rebuilt from the L1 tables for use by later layers."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pyarrow.parquet as pq
from scipy.interpolate import RBFInterpolator

from voynich_glyphs.config import Config
from voynich_glyphs.registration.s2 import apply_h


@dataclass
class S2PageTransform:
    folio: str
    reference_key: str
    homography: np.ndarray            # reference px -> S1 px
    spline: RBFInterpolator | None    # residual field in S1 px
    images: dict[str, dict]           # key -> l1_s2_images row (to_ref, confident, kind, band, ...)

    @classmethod
    def load(cls, cfg: Config, folio: str) -> "S2PageTransform":
        # A new source of word boxes can reuse the S2 transforms for the same S1 scans.
        tdir = cfg.path_of("s2_registration" if "s2_registration" in cfg["paths"] else "registration")
        page = next(r for r in pq.read_table(tdir / "s2_pages.parquet").to_pylist() if r["folio"] == folio)
        tiles = [r for r in pq.read_table(tdir / "s2_tiles.parquet").to_pylist()
                 if r["folio"] == folio and r["used"]]
        spline = None
        if len(tiles) >= 3:
            spline = RBFInterpolator(np.array([[t["x"], t["y"]] for t in tiles]),
                                     np.array([[t["dx"], t["dy"]] for t in tiles]),
                                     kernel="thin_plate_spline", smoothing=page["tps_smoothing"])
        imgs = {r["key"]: r for r in pq.read_table(tdir / "s2_images.parquet").to_pylist() if r["folio"] == folio}
        return cls(folio, page["reference_key"], np.array(page["homography"]).reshape(3, 3), spline, imgs)

    def to_s1(self, key: str, pts: np.ndarray) -> np.ndarray:
        """Image px -> S1 px: H(A p) + field(H(A p))."""
        a = np.array(self.images[key]["to_ref"]).reshape(3, 3)
        q = apply_h(self.homography, apply_h(a, pts))
        return q + (self.spline(q) if self.spline is not None else 0.0)

    def maps(self, key: str, out_shape: tuple[int, int], step: int) -> tuple[np.ndarray, np.ndarray]:
        """cv2.remap maps sampling image ``key`` on the S1 pixel grid: S1 p -> A^-1 H^-1 (p - field(p)),
        the first-order inverse of ``to_s1`` (the field is small and smooth). Evaluated every ``step`` px
        and interpolated bilinearly with grid nodes at multiples of ``step``."""
        h, w = out_shape
        gy, gx = np.mgrid[0:h + step:step, 0:w + step:step].astype(np.float64)
        p = np.c_[gx.ravel(), gy.ravel()]
        d = self.spline(p) if self.spline is not None else 0.0
        a = np.array(self.images[key]["to_ref"]).reshape(3, 3)
        q = apply_h(np.linalg.inv(a) @ np.linalg.inv(self.homography), p - d)
        ux = np.tile((np.arange(w, dtype=np.float32) / step)[None, :], (h, 1))
        uy = np.tile((np.arange(h, dtype=np.float32) / step)[:, None], (1, w))
        mx = cv2.remap(q[:, 0].reshape(gx.shape).astype(np.float32), ux, uy, cv2.INTER_LINEAR)
        my = cv2.remap(q[:, 1].reshape(gx.shape).astype(np.float32), ux, uy, cv2.INTER_LINEAR)
        return mx, my
