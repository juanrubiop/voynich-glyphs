"""Box-to-S1 registration: global similarity by template matching over scales, then per-line and per-word
translation refinement (SPEC sections 5 L1 and 7)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

Rect = tuple[float, float, float, float]  # x, y, w, h


def _render(rects: list[Rect], scale: float, ox: float, oy: float, shape: tuple[int, int],
            sigma: float) -> np.ndarray:
    """Filled rectangles in a raster of ``shape`` whose pixel (0, 0) is at (ox, oy) in rect units; one
    raster pixel is 1/scale rect units. Blurred with ``sigma`` raster pixels."""
    t = np.zeros(shape, np.float32)
    for x, y, w, h in rects:
        x0, y0 = int(np.floor((x - ox) * scale)), int(np.floor((y - oy) * scale))
        x1, y1 = int(np.ceil((x + w - ox) * scale)), int(np.ceil((y + h - oy) * scale))
        t[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = 1.0
    return cv2.GaussianBlur(t, (0, 0), sigma) if sigma > 0 else t


@dataclass
class GlobalFit:
    scale: float   # S1 pixels per box-frame pixel
    tx: float      # S1 x of box-frame origin
    ty: float
    score: float   # normalised cross-correlation at the optimum (not comparable across pages)

    def apply(self, r: Rect) -> Rect:
        x, y, w, h = r
        return (self.scale * x + self.tx, self.scale * y + self.ty, self.scale * w, self.scale * h)


def global_fit(ink_w: np.ndarray, rects: list[Rect], s1_height: int, frame_h: int, factor: int,
               g: dict, frame_w: float | None = None, x_window: tuple[float, float] | None = None,
               rescore=None) -> GlobalFit:
    """Scale and translation of the box frame on the ink proxy at 1/factor resolution.

    Scales are searched around s1_height / frame_h (``scale_range``); positions are limited to those that put
    the frame's vertical centre near the image's (``centre_window``) and, with ``x_window`` (fractions of the
    image width), its horizontal centre inside that range. Every scale contributes its ``peaks_per_scale``
    best NCC positions (at least ``peak_separation_px`` S1 px apart). With ``rescore`` (S1 rects -> float),
    the candidate with the highest rescore among those within ``min_ncc_share`` of the best NCC is kept:
    dense drawing ink can out-correlate sparse text, but boxes on text hold more ink than their surroundings.
    The kept candidate is refined over ``fine_span`` in scale and ``fine_radius_px`` in position."""
    sigma = g["blur_px"] / factor
    img = cv2.GaussianBlur(ink_w, (0, 0), sigma)
    x0 = min(r[0] for r in rects)
    y0 = min(r[1] for r in rects)
    x1 = max(r[0] + r[2] for r in rects)
    y1 = max(r[1] + r[3] for r in rects)
    prior = s1_height / frame_h / factor  # raster pixels per frame pixel

    def ncc_map(s):
        shape = (int(np.ceil((y1 - y0) * s)) + 1, int(np.ceil((x1 - x0) * s)) + 1)
        if shape[0] >= img.shape[0] or shape[1] >= img.shape[1]:
            return None
        t = _render(rects, s, x0, y0, shape, sigma)
        r = cv2.matchTemplate(img, t, cv2.TM_CCOEFF_NORMED)
        # keep the box frame's vertical centre within centre_window x S1 height of the image centre
        half = s * frame_h / 2 - y0 * s
        lo_y = int(np.ceil(s1_height * (0.5 - g["centre_window"]) / factor - half))
        hi_y = int(np.floor(s1_height * (0.5 + g["centre_window"]) / factor - half))
        r[:max(lo_y, 0)] = -np.inf
        r[max(hi_y + 1, 0):] = -np.inf
        if x_window is not None:
            half_x = s * frame_w / 2 - x0 * s
            lo_x = int(np.ceil(img.shape[1] * x_window[0] - half_x))
            hi_x = int(np.floor(img.shape[1] * x_window[1] - half_x))
            r[:, :max(lo_x, 0)] = -np.inf
            r[:, max(hi_x + 1, 0):] = -np.inf
        return r if np.isfinite(r).any() else None

    def fit(v, s, loc):
        return GlobalFit(scale=factor * s, tx=factor * (loc[0] - x0 * s), ty=factor * (loc[1] - y0 * s),
                         score=float(v))

    lo, hi = g["scale_range"]
    sep = max(1, int(round(g["peak_separation_px"] / factor)))
    cands = []
    for s in prior * np.exp(np.linspace(np.log(lo), np.log(hi), g["scale_steps"])):
        r = ncc_map(s)
        if r is None:
            continue
        for _ in range(g["peaks_per_scale"]):
            _, v, _, loc = cv2.minMaxLoc(r)
            if not np.isfinite(v):
                break
            cands.append((v, s, loc))
            r[max(loc[1] - sep, 0):loc[1] + sep + 1, max(loc[0] - sep, 0):loc[0] + sep + 1] = -np.inf
    if not cands:
        raise ValueError("box layout larger than the image at every scale")
    best_v = max(c[0] for c in cands)
    if rescore is not None:
        pool = [c for c in cands if c[0] >= g["min_ncc_share"] * best_v]
        keys = [rescore([fit(*c).apply(rc) for rc in rects]) for c in pool]
        v, s, loc = pool[int(np.nanargmax(np.where(np.isfinite(keys), keys, -np.inf)))]
    else:
        v, s, loc = max(cands, key=lambda c: c[0])

    rad = max(1, int(round(g["fine_radius_px"] / factor)))
    best = (v, s, loc)
    for s2 in s * np.exp(np.linspace(-g["fine_span"], g["fine_span"], g["fine_steps"])):
        r = ncc_map(s2)
        if r is None:
            continue
        ly, lx = max(loc[1] - rad, 0), max(loc[0] - rad, 0)
        win = r[ly:loc[1] + rad + 1, lx:loc[0] + rad + 1]
        if not np.isfinite(win).any():
            continue
        _, v2, _, l2 = cv2.minMaxLoc(win)
        if v2 > best[0]:
            best = (v2, s2, (l2[0] + lx, l2[1] + ly))
    return fit(*best)


@dataclass
class Shift:
    dx: float
    dy: float
    score: float     # NCC at the chosen offset; NaN when the window has no contrast
    accepted: bool   # False: no contrast or score below the configured minimum; shift set to the prior


@dataclass
class ScoreMap:
    ncc: np.ndarray | None   # (2s+1, 2s+1) NCC over offsets; None when there is no contrast
    s: int                   # half-size in raster pixels
    factor: int
    cx: float                # centre of the rectangles (S1 pixels), where the displacement field is read
    cy: float


def score_map(ink_r: np.ndarray, rects_s1: list[Rect], factor: int, p: dict) -> ScoreMap:
    """NCC between the rectangles (with a pad_px margin of zeros) and the ink proxy at 1/factor resolution,
    for every translation within +-search_px."""
    pad, search, sigma = p["pad_px"] / factor, p["search_px"] / factor, p["blur_px"] / factor
    rr = [(x / factor, y / factor, w / factor, h / factor) for x, y, w, h in rects_s1]
    bx0 = min(r[0] for r in rr) - pad
    by0 = min(r[1] for r in rr) - pad
    bx1 = max(r[0] + r[2] for r in rr) + pad
    by1 = max(r[1] + r[3] for r in rr) + pad
    cx, cy = (bx0 + bx1) / 2 * factor, (by0 + by1) / 2 * factor
    ox, oy = int(np.floor(bx0)), int(np.floor(by0))
    shape = (int(np.ceil(by1)) - oy, int(np.ceil(bx1)) - ox)
    t = _render(rr, 1.0, ox, oy, shape, sigma)
    s = int(np.ceil(search))
    by, bxx = s + shape[0], s + shape[1]
    big = cv2.copyMakeBorder(ink_r, by, by, bxx, bxx, cv2.BORDER_CONSTANT, value=0)
    win = big[oy - s + by:oy + s + by + shape[0], ox - s + bxx:ox + s + bxx + shape[1]]
    win = cv2.GaussianBlur(win, (0, 0), sigma) if sigma > 0 else win
    if t.std() == 0 or win.std() == 0:
        return ScoreMap(None, s, factor, cx, cy)
    r = np.nan_to_num(cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED), nan=-1.0)
    return ScoreMap(r, s, factor, cx, cy)


def pick(m: ScoreMap, prior: tuple[float, float], sigma_px: float, weight: float, min_score: float) -> Shift:
    """Offset maximising NCC - weight * (distance to the prior / sigma_px)^2 (S1 pixels)."""
    if m.ncc is None:
        return Shift(prior[0], prior[1], float("nan"), False)
    k = np.arange(-m.s, m.s + 1) * m.factor
    pen = weight * (((k[None, :] - prior[0]) ** 2 + (k[:, None] - prior[1]) ** 2) / sigma_px ** 2)
    obj = m.ncc - pen
    iy, ix = np.unravel_index(np.argmax(obj), obj.shape)
    v = float(m.ncc[iy, ix])
    if v < min_score:
        return Shift(prior[0], prior[1], v, False)
    return Shift(float(k[ix]), float(k[iy]), v, True)


class Field:
    """Smooth displacement over the page: a polynomial of the given total degree in normalised x, y."""

    def __init__(self, degree: int, scale: float):
        self.degree, self.scale = degree, scale
        self.cx = np.zeros(self._nterms())
        self.cy = np.zeros(self._nterms())

    def _nterms(self) -> int:
        return (self.degree + 1) * (self.degree + 2) // 2

    def _design(self, x, y) -> np.ndarray:
        x, y = np.asarray(x, float) / self.scale, np.asarray(y, float) / self.scale
        return np.stack([x ** i * y ** (d - i) for d in range(self.degree + 1) for i in range(d + 1)], -1)

    def __call__(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        a = self._design(x, y)
        return a @ self.cx, a @ self.cy

    def fit(self, x, y, dx, dy, w, huber_px: float, iters: int) -> None:
        """Weighted least squares with Huber reweighting on the residual length."""
        a = self._design(x, y)
        w = np.asarray(w, float)
        if (w > 0).sum() < self._nterms():
            return
        ww = w.copy()
        for _ in range(iters):
            sw = np.sqrt(ww)[:, None]
            self.cx = np.linalg.lstsq(a * sw, np.asarray(dx) * sw[:, 0], rcond=None)[0]
            self.cy = np.linalg.lstsq(a * sw, np.asarray(dy) * sw[:, 0], rcond=None)[0]
            px, py = self(x, y)
            r = np.hypot(px - dx, py - dy)
            ww = w * np.where(r <= huber_px, 1.0, huber_px / np.maximum(r, 1e-9))


def refine_lines(maps: list[ScoreMap], page_scale: float, p: dict) -> tuple[list[Shift], Field]:
    """Alternate between picking each line's offset under a prior centred on the displacement field and
    refitting the field robustly to the picked offsets."""
    field = Field(p["field_degree"], page_scale)
    xs = np.array([m.cx for m in maps])
    ys = np.array([m.cy for m in maps])
    shifts: list[Shift] = []
    for _ in range(p["iterations"]):
        px, py = field(xs, ys)
        shifts = [pick(m, (fx, fy), p["prior_sigma_px"], p["prior_weight"], p["min_score"])
                  for m, fx, fy in zip(maps, px, py)]
        w = np.array([max(s.score, 0.0) if s.accepted else 0.0 for s in shifts])
        field.fit(xs, ys, [s.dx for s in shifts], [s.dy for s in shifts], w, p["huber_px"], p["huber_iters"])
    px, py = field(xs, ys)
    shifts = [pick(m, (fx, fy), p["prior_sigma_px"], p["prior_weight"], p["min_score"])
              for m, fx, fy in zip(maps, px, py)]
    return shifts, field


def coverage(ink_r: np.ndarray, rects_s1: list[Rect], factor: int, ring_px: float) -> np.ndarray:
    """Per rectangle: mean ink inside divided by mean ink in a surrounding ring (a registration proxy:
    well-placed boxes hold more ink than their surroundings). Infinite when only the inside has ink, NaN
    when neither has."""
    ii = cv2.integral(ink_r.astype(np.float64))
    H, W = ink_r.shape

    def total(x0, y0, x1, y1):
        x0, y0 = int(np.clip(round(x0), 0, W)), int(np.clip(round(y0), 0, H))
        x1, y1 = int(np.clip(round(x1), 0, W)), int(np.clip(round(y1), 0, H))
        if x1 <= x0 or y1 <= y0:
            return 0.0, 0
        return ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0], (x1 - x0) * (y1 - y0)

    ring = ring_px / factor
    out = []
    for x, y, w, h in rects_s1:
        x0, y0, x1, y1 = x / factor, y / factor, (x + w) / factor, (y + h) / factor
        si, ni = total(x0, y0, x1, y1)
        so, no = total(x0 - ring, y0 - ring, x1 + ring, y1 + ring)
        so, no = so - si, no - ni
        inner = si / ni if ni else np.nan
        outer = so / no if no else np.nan
        if outer and outer > 0:
            out.append(inner / outer)
        else:
            out.append(np.inf if inner and inner > 0 else np.nan)
    return np.array(out, float)
