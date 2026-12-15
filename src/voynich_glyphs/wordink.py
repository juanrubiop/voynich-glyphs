"""A word's own ink, shared by L4 and L5.

1. The word's L2 polygon (convex hull of its ink components), grown a little since L3 masks are slightly wider
   than the L2 binary: excludes neighbouring words inside the region margin.
2. For paragraph lines, a text band: the line's centre line (robust fit through the words' ink medians) and body
   height (median inter-quartile height of the words' ink). Ink components whose centroid lies farther from the
   centre line than band_factor x body height are dropped: fragments of the lines above and below that fall
   inside the polygon (descenders, tall gallows of other lines), unless their vertical extent crosses the line's
   core (centre line +- core_factor x body height), as the line's own tall gallows do. A line with no other
   band line above it within open_gap_factor x body height (the first line of a paragraph) keeps everything
   above its centre: its gallows heads and flourishes cannot belong to a line above. Words whose own ink median
   is more than guard_factor x body height off the centre line get no band.
3. Optional bands on circular loci measure the same distances radially. The centre of writing can depart
   from a fitted circle, so each word uses its local radius, checked against the neighbouring words.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np


def grow_kernel(px: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1,) * 2)


def own_region(word: dict, x0: int, y0: int, w: int, h: int, kern: np.ndarray) -> np.ndarray:
    own = np.zeros((h, w), np.uint8)
    pts = np.c_[np.array(word["polygon_x"]) - x0, np.array(word["polygon_y"]) - y0].round().astype(np.int32)
    cv2.fillPoly(own, [pts], 1)
    return cv2.dilate(own, kern) > 0


@dataclass
class Band:
    a: float          # centre line y = a + b * x (S1 px)
    b: float
    half: float       # half-width of the band, S1 px
    core: float = 0.0  # half-width of the line's core (body), S1 px
    open_above: bool = False  # no line above: components above the centre line are kept

    def keep_components(self, mask: np.ndarray, x0: int, y0: int) -> np.ndarray:
        """Mask pixels of the components whose centroid lies within the band, or whose vertical extent crosses
        the line's core: tall gallows of the line itself reach down through the core even when their centre of
        mass lies above the band; fragments of the neighbouring lines do not."""
        n, lab, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        keep = np.zeros(n, bool)
        for k in range(1, n):
            cx, cy = cents[k][0] + x0, cents[k][1] + y0
            c = self.a + self.b * cx
            top = stats[k, cv2.CC_STAT_TOP] + y0
            bottom = top + stats[k, cv2.CC_STAT_HEIGHT]
            keep[k] = (abs(cy - c) <= self.half or (top <= c + self.core and bottom >= c - self.core)
                       or (self.open_above and cy < c))
        return keep[lab]


@dataclass
class RingBand:
    cx: float
    cy: float
    radius: float
    half: float
    core: float

    def keep_components(self, mask: np.ndarray, x0: int, y0: int) -> np.ndarray:
        """Retain entire components near the written ring, including tall glyphs reaching its core."""
        n, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        ys, xs = np.nonzero(mask)
        k = labels[ys, xs]
        d = np.hypot(xs + x0 - self.cx, ys + y0 - self.cy) - self.radius
        area = np.bincount(k, minlength=n)
        mean = np.bincount(k, weights=d, minlength=n) / np.maximum(area, 1)
        lo, hi = np.full(n, np.inf), np.full(n, -np.inf)
        np.minimum.at(lo, k, d)
        np.maximum.at(hi, k, d)
        keep = (abs(mean) <= self.half) | ((lo <= self.core) & (hi >= -self.core))
        keep[0] = False
        return keep[labels]


def ring_bands(words: list[dict], masks: dict[str, tuple], circles: dict, p: dict) -> dict[str, RingBand]:
    """Estimate a typical radial body height per locus from the median within-word ink IQR."""
    measurements = defaultdict(list)
    for w in words:
        key = (w["folio"], w["line_id"])
        if (w["locus_type"] or "")[:1] != "C" or key not in circles or w["word_id"] not in masks:
            continue
        cx, cy, _ = circles[key]
        mask, x0, y0 = masks[w["word_id"]]
        ys, xs = np.nonzero(mask)
        if len(xs) < p["min_ink_px"]:
            continue
        dx, dy = xs + x0 - cx, ys + y0 - cy
        q1, median, q3 = np.percentile(np.hypot(dx, dy), [25, 50, 75])
        angle = np.arctan2(np.median(dy), np.median(dx))
        measurements[key].append((angle, median, q3 - q1, w["word_id"]))

    out = {}
    for key, samples in measurements.items():
        if len(samples) < p["min_words"]:
            continue
        ordered = sorted(samples)
        angles, radii, iqrs, ids = zip(*ordered)
        gaps = np.diff(angles, append=angles[0] + 2 * np.pi)
        body = np.median(iqrs)
        if max(gaps) >= np.pi or body <= 0:  # no enclosed centre, or no measurable body height
            continue
        for i, wid in enumerate(ids):
            # Interpolate across this word from its two angular neighbours, including across the seam.
            left, right = gaps[i - 1], gaps[i]
            if left + right == 0:
                continue
            expected = (right * radii[i - 1] + left * radii[(i + 1) % len(ids)]) / (left + right)
            if abs(radii[i] - expected) <= p["guard_factor"] * body:
                cx, cy, _ = circles[key]
                out[wid] = RingBand(cx, cy, radii[i], p["band_factor"] * body, p["core_factor"] * body)
    return out


def line_bands(words: list[dict], masks: dict[str, tuple[np.ndarray, int, int]], p: dict) -> dict[str, Band]:
    """Band per word for paragraph lines with at least ``min_words`` words. ``masks``: word_id -> (own mask,
    x0, y0)."""
    by_line = defaultdict(list)
    for w in words:
        if (w["locus_type"] or "")[:1] in p["types"] and w["word_id"] in masks:
            by_line[(w["folio"], w["line_id"])].append(w)
    fits = []  # (folio, a, b, body, x_lo, x_hi, words)
    for (folio, _), ws in by_line.items():
        pts, iqr = [], []
        for w in ws:
            m, x0, y0 = masks[w["word_id"]]
            ys, xs = np.nonzero(m)
            if len(ys) < p["min_ink_px"]:
                continue
            pts.append((float(np.median(xs)) + x0, float(np.median(ys)) + y0, len(ys)))
            q1, q3 = np.percentile(ys, [25, 75])
            iqr.append(q3 - q1)
        if len(pts) < p["min_words"]:
            continue
        a_ = np.array(pts)
        x, y, wt = a_[:, 0], a_[:, 1], np.sqrt(a_[:, 2])
        b, a = 0.0, float(np.median(y))
        for _ in range(p["fit_iters"]):  # weighted fit with a cap on residuals (robust to odd words)
            A = np.c_[np.ones_like(x), x] * wt[:, None]
            coef = np.linalg.lstsq(A, y * wt, rcond=None)[0]
            r = y - (coef[0] + coef[1] * x)
            s = max(np.median(np.abs(r)) * 1.4826, 1.0)
            wt = np.sqrt(a_[:, 2]) * np.clip(p["huber_k"] * s / np.maximum(np.abs(r), 1e-9), 0, 1)
            a, b = float(coef[0]), float(coef[1])
        xs_all = [masks[w["word_id"]][1] for w in ws] + [masks[w["word_id"]][1] + masks[w["word_id"]][0].shape[1]
                                                          for w in ws]
        fits.append((folio, a, b, float(np.median(iqr)), min(xs_all), max(xs_all), ws))
    out = {}
    for i, (folio, a, b, body, lo, hi, ws) in enumerate(fits):
        xm = 0.5 * (lo + hi)
        c = a + b * xm
        gaps = [c - (a2 + b2 * xm) for f2, a2, b2, _, lo2, hi2, _ in (fits[j] for j in range(len(fits)) if j != i)
                if f2 == folio and min(hi, hi2) > max(lo, lo2)]
        above = [g for g in gaps if g > 0]
        open_above = not above or min(above) > p["open_gap_factor"] * body
        for w in ws:
            m, x0, y0 = masks[w["word_id"]]
            ys, xs = np.nonzero(m)
            if len(ys) < p["min_ink_px"]:
                continue
            # A word whose own ink sits off the line's centre line is not trusted to the band (it may belong
            # to another physical line, or the fit may not describe it): no filtering for it.
            resid = float(np.median(ys)) + y0 - (a + b * (float(np.median(xs)) + x0))
            if abs(resid) <= p["guard_factor"] * body:
                out[w["word_id"]] = Band(a, b, p["band_factor"] * body, p["core_factor"] * body, open_above)
    return out


def own_masks(words: list[dict], l3_masks: dict[str, dict], grow_px: int, decode) -> dict[str, tuple]:
    """word_id -> (mask within the grown polygon, x0, y0) from L3 mask rows at one threshold."""
    kern = grow_kernel(grow_px)
    out = {}
    for w in words:
        m = l3_masks.get(w["word_id"])
        if m is None:
            continue
        own = own_region(w, m["x0"], m["y0"], m["w"], m["h"], kern)
        out[w["word_id"]] = (decode(m["rle"], (m["h"], m["w"])) & own, m["x0"], m["y0"])
    return out
