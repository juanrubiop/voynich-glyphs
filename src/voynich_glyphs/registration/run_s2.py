"""L1 for S2: register every S2 image of the pilot pages into the S1 pixel frame."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

import cv2
import numpy as np
import pyarrow.parquet as pq

from voynich_glyphs.config import Config
from voynich_glyphs.images import checked_path, load_s1
from voynich_glyphs.registration.s2 import (
    BandFit, Residual, apply_h, dihedral_ecc, ecc_affine, load_gray, measure_residual, overlap_ncc, sift_match,
    to_u8,
)

log = logging.getLogger(__name__)
LAYER = "l1"
BAND_RE = re.compile(r"\+([A-Z]{2}[A-Z0-9]+?)_(\d{3})_F")


@dataclass
class S2Page:
    folio: str
    page_row: dict
    image_rows: list[dict]
    tile_rows: list[dict]
    overlay: np.ndarray


def s2_files(cfg: Config, folio: str) -> dict[str, list[dict]]:
    t = pq.read_table(cfg.path_of("l0_manifest"), columns=["source_id", "key", "role", "folio"]).to_pylist()
    out: dict[str, list[dict]] = {}
    for r in t:
        if r["source_id"] == "S2" and r["folio"] == folio and r["role"] != "documentation":
            out.setdefault(r["role"], []).append(r)
    for v in out.values():
        v.sort(key=lambda r: r["key"])
    return out


def band_of(key: str) -> tuple[str | None, int | None]:
    m = BAND_RE.search(key)
    return (m.group(1), int(m.group(2))) if m else (None, None)


def s1_to_ref_maps(out_shape, h: np.ndarray, spline, scale: float, step: int):
    """cv2.remap maps sampling the reference band for an output raster of ``out_shape`` that is the S1
    frame scaled by ``scale``: S1 point p maps to H^-1(p - field(p)) (first-order inverse of the forward
    mapping, the field being small and smooth); the field is evaluated every ``step`` output pixels and
    interpolated."""
    H, W = out_shape
    gy, gx = np.mgrid[0:H + step:step, 0:W + step:step].astype(np.float64)
    p = np.c_[gx.ravel(), gy.ravel()] / scale
    d = spline(p) if spline is not None else np.zeros_like(p)
    q = apply_h(np.linalg.inv(h), p - d)
    # Bilinear interpolation of the coarse grid with node k at output pixel k * step (corner-aligned;
    # cv2.resize would align pixel centres and shift the grid by half a step).
    ux = np.tile((np.arange(W, dtype=np.float32) / step)[None, :], (H, 1))
    uy = np.tile((np.arange(H, dtype=np.float32) / step)[:, None], (1, W))
    gxq = q[:, 0].reshape(gx.shape).astype(np.float32)
    gyq = q[:, 1].reshape(gx.shape).astype(np.float32)
    mx = cv2.remap(gxq, ux, uy, cv2.INTER_LINEAR)
    my = cv2.remap(gyq, ux, uy, cv2.INTER_LINEAR)
    return mx, my


def register_page(cfg: Config, folio: str) -> S2Page:
    rc = cfg["registration"]
    sc = rc["s2"]
    version, chash = cfg.layer_version(LAYER), cfg.hash
    files = s2_files(cfg, folio)
    raws = files.get("raw_tiffs", [])
    cands = [r for r in raws if band_of(r["key"])[0] == sc["reference_band"]]
    if not cands:
        raise ValueError(f"{folio}: no {sc['reference_band']} raw band")
    ref_row = min(cands, key=lambda r: band_of(r["key"])[1])
    pct = tuple(sc["stretch_percentiles"])
    ref = load_gray(checked_path(cfg, ref_row["key"]), pct)
    s1_rgb = load_s1(cfg, folio)
    s1_gray = s1_rgb[:, :, rc["ink_proxy"]["channel"]].astype(np.float32) / 255.0

    m = sift_match(ref, s1_gray, sc["sift"]["factor_s2"], sc["sift"]["factor_s1"], sc["sift"], affine=False)
    res = measure_residual(s1_rgb, ref, m.model, rc["ink_proxy"], sc["residual"], cfg["project"]["random_seed"])
    spline = res.spline()

    image_rows = []

    def row(r, kind, fit: BandFit, extra=None):
        band, seq = band_of(r["key"])
        image_rows.append({
            "folio": folio, "key": r["key"], "kind": kind, "band": band, "capture_seq": seq,
            "to_ref": [float(v) for v in fit.affine.ravel()], "method": fit.method, "score": fit.score,
            "confident": fit.confident, "extra_json": json.dumps(extra or {}, sort_keys=True),
            "layer_version": version, "config_hash": chash,
        })

    for r in raws:
        if r["key"] == ref_row["key"]:
            row(r, "raw_band", BandFit(np.eye(3), "reference", 1.0, True))
            continue
        band = load_gray(checked_path(cfg, r["key"]), pct)
        row(r, "raw_band", ecc_affine(ref, band, sc["band_ecc"]))
    for role in ("processed_images", "lab_true_color_tiff", "rgb_true_color_jpeg"):
        for r in files.get(role, []):
            img = load_gray(checked_path(cfg, r["key"]), pct)
            d = sc["derived"]
            cands = [dihedral_ecc(img, ref, d)]
            extra = {"shape": list(img.shape)}
            f_ref = sc["sift"]["factor_s2"]
            f_img = max(1, round(f_ref * max(img.shape) / max(ref.shape)))
            try:
                mm = sift_match(img, ref, f_img, f_ref, sc["sift"], affine=True)
                cands.append(BandFit(mm.model, "sift_affine", float(mm.n_inliers), True))
                extra["sift_inliers"] = mm.n_inliers
            except ValueError as exc:
                extra["sift_error"] = str(exc)
            # Pick by a validation score common to both methods.
            scored = []
            for c in cands:
                v = overlap_ncc(img, ref, c.affine, d["validate_factor"], d["blur_px"], d["min_overlap"])
                extra[f"validation_{c.method}"] = v
                scored.append((-1.0 if np.isnan(v) else v, c))
            v, best = max(scored, key=lambda t: t[0])
            fit = BandFit(best.affine, best.method, v, v >= d["min_validation"])
            row(r, role.removesuffix("s") if role == "processed_images" else role, fit, extra)

    tile_rows = [{"folio": folio, "x": float(p[0]), "y": float(p[1]), "dx": float(s[0]), "dy": float(s[1]),
                  "response": float(rr), "used": bool(u), "layer_version": version, "config_hash": chash}
                 for p, s, rr, u in zip(res.points, res.shifts, res.response, res.used)]
    page_row = {
        "folio": folio, "reference_key": ref_row["key"], "ref_width": ref.shape[1], "ref_height": ref.shape[0],
        "homography": [float(v) for v in m.model.ravel()], "sift_matches": m.n_matches,
        "sift_inliers": m.n_inliers, "tps_smoothing": res.smoothing, "n_tiles": len(tile_rows),
        "n_tiles_used": int(res.used.sum()), "residual_raw_median_px": res.raw_median,
        "field_cv_median_px": res.cv_median, "field_cv_p90_px": res.cv_p90,
        "n_images": len(image_rows), "n_low_confidence": sum(not r["confident"] for r in image_rows),
        "layer_version": version, "config_hash": chash,
    }
    overlay = _overlay(s1_gray, ref, m.model, spline, res, rc["qa"])
    return S2Page(folio, page_row, image_rows, tile_rows, overlay)


def _overlay(s1_gray, ref, h, spline, res: Residual, q) -> np.ndarray:
    """S1 green channel in cyan, the reference band resampled into S1 in red (grey where they agree);
    residual tile shifts as arrows (magnified). The resampled band is matched to S1's mean and spread over
    the area it covers, so brightness differences do not hide the geometry."""
    k = q["overlay_scale"]
    a = cv2.resize(s1_gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    mx, my = s1_to_ref_maps(a.shape, h, spline, k, q["remap_step"])
    b = cv2.remap(ref, mx, my, cv2.INTER_LINEAR, borderValue=-1)
    valid = b >= 0
    if valid.any():
        b = (b - b[valid].mean()) / max(b[valid].std(), 1e-6) * a[valid].std() + a[valid].mean()
    b[~valid] = 0
    img = np.dstack([to_u8(a), to_u8(a), to_u8(b)])
    mag = q["arrow_gain"]
    for (x, y), (dx, dy), u in zip(res.points, res.shifts, res.used):
        p0 = (int(x * k), int(y * k))
        p1 = (int((x + mag * dx) * k), int((y + mag * dy) * k))
        cv2.arrowedLine(img, p0, p1, (0, 200, 0) if u else (0, 0, 255), 1, tipLength=0.3)
    return img


def overlay_from_tables(cfg: Config, folio: str) -> np.ndarray:
    """Rebuild the S2 overlay from the stored L1 tables (homography and tile control points), so the
    picture shows the transform as stored, not as computed in memory."""
    rc = cfg["registration"]
    tdir = cfg.path_of("registration")
    page = next(r for r in pq.read_table(tdir / "s2_pages.parquet").to_pylist() if r["folio"] == folio)
    tiles = [r for r in pq.read_table(tdir / "s2_tiles.parquet").to_pylist() if r["folio"] == folio]
    res = Residual(np.array([[t["x"], t["y"]] for t in tiles]).reshape(-1, 2),
                   np.array([[t["dx"], t["dy"]] for t in tiles]).reshape(-1, 2),
                   np.array([t["response"] for t in tiles]), np.array([t["used"] for t in tiles], bool),
                   page["tps_smoothing"], page["field_cv_median_px"], page["field_cv_p90_px"],
                   page["residual_raw_median_px"])
    ref = load_gray(checked_path(cfg, page["reference_key"]), tuple(rc["s2"]["stretch_percentiles"]))
    s1_gray = load_s1(cfg, folio)[:, :, rc["ink_proxy"]["channel"]].astype(np.float32) / 255.0
    return _overlay(s1_gray, ref, np.array(page["homography"]).reshape(3, 3), res.spline(), res, rc["qa"])


def run(cfg: Config) -> list[S2Page]:
    out = []
    for p in cfg["pilot"]:
        if not p.get("s2"):
            continue
        page = register_page(cfg, p["folio"])
        pr = page.page_row
        log.info("%s S2: %d inliers, tiles %d/%d, residual raw %.2f px, field CV median %.2f p90 %.2f, "
                 "%d images (%d low confidence)", p["folio"], pr["sift_inliers"], pr["n_tiles_used"],
                 pr["n_tiles"], pr["residual_raw_median_px"], pr["field_cv_median_px"], pr["field_cv_p90_px"],
                 pr["n_images"], pr["n_low_confidence"])
        out.append(page)
    return out
