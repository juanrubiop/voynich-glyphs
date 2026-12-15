"""Candidate ink (not covered by any glyph unit), tiles, and the images shown to the model.

All geometry in the S1 pixel frame. Sizes in the coverage config are in units of the page body height (median
L2 word box height), so the same settings fit pages written at different sizes.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import cv2
import numpy as np

from voynich_glyphs import rle


@dataclass
class Candidate:
    cand_id: str
    folio: str
    x0: int
    y0: int
    mask: np.ndarray            # local mask at (x0, y0)
    mean_score: float
    origin: str                 # uncovered | pointed | planted_outlined
    round: int
    unit_id: str | None = None  # planted cases: the glyph unit shown as a candidate
    too_large: bool = False
    far: bool = False           # beyond near_text_body of the text: not outlined in round 1

    @property
    def area(self) -> int:
        return int(self.mask.sum())

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self.x0, self.y0, self.x0 + self.mask.shape[1], self.y0 + self.mask.shape[0]

    @property
    def centre(self) -> tuple[float, float]:
        ys, xs = np.nonzero(self.mask)
        return float(xs.mean() + self.x0), float(ys.mean() + self.y0)


@dataclass
class Tile:
    folio: str
    core: tuple[int, int, int, int]       # x0, y0, x1, y1
    view: tuple[int, int, int, int]       # core plus context, clipped to the page
    round: int
    candidates: list[Candidate] = field(default_factory=list)
    untinted: list[dict] = field(default_factory=list)  # planted unmarked: {"unit_id", "x", "y", "mask", "x0", "y0"}


def cand_id(folio: str, rnd: int, x0: int, y0: int, area: int, origin: str) -> str:
    return hashlib.sha256(f"{folio}|{rnd}|{x0}|{y0}|{area}|{origin}".encode()).hexdigest()[:16]


def page_body(words: list[dict], fallback: float) -> float:
    """Median of min(width, height) of the L2 word boxes: the line height for horizontal words, also for
    rotated or vertical words (circular text, labels). Pages without word boxes get ``fallback``."""
    return float(np.median([min(w["w"], w["h"]) for w in words])) if words else fallback


def split_tiles(tiles: list[Tile], ink: np.ndarray, body: float, tp: dict) -> list[Tile]:
    """Quarter tiles holding more than max_outlines candidates (outlines reassigned by view; quarters with
    neither ink nor outlines dropped)."""
    H, W = ink.shape
    ov = int(round(tp["overlap_body"] * body))
    out, todo = [], list(tiles)
    while todo:
        t = todo.pop()
        x0, y0, x1, y1 = t.core
        if len(t.candidates) <= tp["max_outlines"] or min(x1 - x0, y1 - y0) < 2 * tp["min_split_body"] * body:
            out.append(t)
            continue
        xm, ym = (x0 + x1) // 2, (y0 + y1) // 2
        for core in ((x0, y0, xm, ym), (xm, y0, x1, ym), (x0, ym, xm, y1), (xm, ym, x1, y1)):
            view = (max(core[0] - ov, 0), max(core[1] - ov, 0), min(core[2] + ov, W), min(core[3] + ov, H))
            sub = Tile(t.folio, core, view, t.round)
            sub.candidates = [c for c in t.candidates if view[0] <= c.centre[0] < view[2]
                              and view[1] <= c.centre[1] < view[3]]
            if sub.candidates or ink[core[1]:core[3], core[0]:core[2]].sum() >= tp["min_ink_px"] / 4:
                todo.append(sub)
    return sorted(out, key=lambda t: (t.core[1], t.core[0]))


def unit_mask(u: dict) -> np.ndarray:
    return rle.decode(u["rle"], (u["region_h"], u["region_w"]))


def covered_mask(units: list[dict], shape: tuple[int, int], grow_px: int) -> np.ndarray:
    cov = np.zeros(shape, bool)
    for u in units:
        m = unit_mask(u)
        y0, x0 = u["region_y0"], u["region_x0"]
        cov[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] |= m
    if grow_px > 0:
        cov = cv2.dilate(cov.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow_px + 1,) * 2)) > 0
    return cov


def find_candidates(folio: str, score: np.ndarray, covered: np.ndarray, body: float, p: dict, rnd: int = 1,
                    origin: str = "uncovered", thr: float | None = None,
                    within: np.ndarray | None = None) -> list[Candidate]:
    """Ink components (score >= thr) mostly outside the covered mask, grouped when close."""
    thr = p["ink_threshold"] if thr is None else thr
    ink = score >= thr
    if within is not None:
        ink &= within
    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    if n <= 1:
        return []
    area = stats[:, cv2.CC_STAT_AREA].astype(float)
    cov_cnt = np.bincount(lab[covered], minlength=n).astype(float)
    unc = 1.0 - np.divide(cov_cnt, area, out=np.ones(n), where=area > 0)
    keep = (area >= p["min_component_px"]) & (unc >= p["min_uncovered_fraction"])
    keep[0] = False
    kept = keep[lab] & ~covered
    if not kept.any():
        return []
    g = int(p["group_gap_px"])
    grouped = cv2.dilate(kept.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g + 1,) * 2)) \
        if g > 0 else kept.astype(np.uint8)
    m, glab, gstats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    out = []
    max_ext = p["max_extent_body"] * body
    for k in range(1, m):
        x, y, w, h = (int(v) for v in gstats[k, :4])
        local = (glab[y:y + h, x:x + w] == k) & kept[y:y + h, x:x + w]
        if local.sum() < max(p["min_component_px"], p["min_area_body2"] * body * body):
            continue
        ys, xs = np.nonzero(local)
        x0, y0 = x + int(xs.min()), y + int(ys.min())
        local = local[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        a = int(local.sum())
        sc = float(score[y0:y0 + local.shape[0], x0:x0 + local.shape[1]][local].mean())
        out.append(Candidate(cand_id(folio, rnd, x0, y0, a, origin), folio, x0, y0, local, sc, origin, rnd,
                             too_large=max(local.shape) > max_ext))
    return out


def near_text_zone(covered: np.ndarray, words: list[dict], body: float, p: dict) -> np.ndarray:
    z = covered.astype(np.uint8)
    for w in words:
        x0, y0 = int(max(w["box_x"], 0)), int(max(w["box_y"], 0))
        z[y0:int(w["box_y"] + w["box_h"]), x0:int(w["box_x"] + w["box_w"])] = 1
    r = int(round(p["near_text_body"] * body))
    return cv2.dilate(z, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0


def make_tiles(folio: str, shape: tuple[int, int], body: float, ink: np.ndarray, tp: dict) -> list[Tile]:
    H, W = shape
    s = max(int(round(tp["size_body"] * body)), 64)
    ov = int(round(tp["overlap_body"] * body))
    tiles = []
    for y in range(0, H, s):
        for x in range(0, W, s):
            core = (x, y, min(x + s, W), min(y + s, H))
            if ink[core[1]:core[3], core[0]:core[2]].sum() < tp["min_ink_px"]:
                continue
            view = (max(core[0] - ov, 0), max(core[1] - ov, 0), min(core[2] + ov, W), min(core[3] + ov, H))
            tiles.append(Tile(folio, core, view, 1))
    return tiles


def assign(tiles: list[Tile], cands: list[Candidate]) -> list[Candidate]:
    """Each candidate is outlined in every tile whose view holds its centre (so no candidate appears unmarked
    in a neighbour's margin); returns those whose centre lies in no tile core."""
    left = []
    for c in cands:
        cx, cy = c.centre
        for t in tiles:
            if t.view[0] <= cx < t.view[2] and t.view[1] <= cy < t.view[3]:
                t.candidates.append(c)
        if not any(t.core[0] <= cx < t.core[2] and t.core[1] <= cy < t.core[3] for t in tiles):
            left.append(c)
    return left


def render(rgb: np.ndarray, covered: np.ndarray, tile: Tile, tp: dict) -> tuple[bytes, float]:
    """JPEG of the tile view: extracted glyphs tinted, candidates outlined and numbered (1-based, in tile
    order). Planted unmarked units are removed from the tint. Returns (jpeg bytes, scale view -> image)."""
    x0, y0, x1, y1 = tile.view
    crop = rgb[y0:y1, x0:x1]
    cov = covered[y0:y1, x0:x1].copy()
    for c in tile.candidates:
        if c.origin == "planted_outlined":
            _clear(cov, c.mask, c.x0 - x0, c.y0 - y0, tp["outline_pad_px"] + 2)
    for u in tile.untinted:
        _clear(cov, u["mask"], u["x0"] - x0, u["y0"] - y0, tp["outline_pad_px"] + 2)
    s = tp["upscale_to_px"] / max(crop.shape[:2])
    size = (max(int(round(crop.shape[1] * s)), 1), max(int(round(crop.shape[0] * s)), 1))
    img = cv2.resize(crop, size, interpolation=cv2.INTER_LANCZOS4 if s > 1 else cv2.INTER_AREA).astype(np.float32)
    covr = cv2.resize(cov.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST) > 0
    a = tp["covered_tint_alpha"]
    img[covr] = (1 - a) * img[covr] + a * np.array(tp["covered_tint_rgb"], np.float32)
    img = img.clip(0, 255).astype(np.uint8)
    col = tuple(int(v) for v in tp["outline_rgb"])
    pad = tp["outline_pad_px"]
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1,) * 2)
    for i, c in enumerate(tile.candidates, 1):
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        _paste(m, c.mask, c.x0 - x0, c.y0 - y0)
        m = cv2.dilate(m, kern)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cnts = [(cn.astype(np.float32) * s).round().astype(np.int32) for cn in cnts]
        cv2.polylines(img, cnts, True, col, 2, cv2.LINE_AA)
        bx, by = int((c.x0 - x0) * s), int((c.y0 - y0) * s)
        txt = str(i)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, tp["label_scale"], 2)
        tx, ty = max(bx - tw - 4, 0), max(by, th + 2)
        cv2.rectangle(img, (tx - 1, ty - th - 2), (tx + tw + 1, ty + 2), (255, 255, 255), -1)
        cv2.putText(img, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, tp["label_scale"], col, 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, tp["jpeg_quality"]])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes(), s


def _paste(dst: np.ndarray, m: np.ndarray, ox: int, oy: int) -> None:
    H, W = dst.shape
    ys0, xs0 = max(-oy, 0), max(-ox, 0)
    ys1, xs1 = min(m.shape[0], H - oy), min(m.shape[1], W - ox)
    if ys1 > ys0 and xs1 > xs0:
        dst[oy + ys0:oy + ys1, ox + xs0:ox + xs1] |= m[ys0:ys1, xs0:xs1].astype(dst.dtype)


def _clear(cov: np.ndarray, m: np.ndarray, ox: int, oy: int, grow: int) -> None:
    tmp = np.zeros(cov.shape, np.uint8)
    _paste(tmp, m, ox, oy)
    tmp = cv2.dilate(tmp, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2))
    cov &= tmp == 0
