"""Per-page ink model (SPEC section 7: ink darkness and colour separating ink from parchment and paint).

Features per pixel: a black-hat darkness response relative to the local background (strokes, not broad
painted areas), plus the image's colour channels where it has them. Class samples come from L2 geometry:

- ink: the darkest pixels inside the snapped word polygons;
- parchment: the lightest pixels inside the registered word boxes;
- other: everything on the page well away from text (parchment, paint, drawings).

The continuous map is an ink score in [0, 1], the product of two interpretable factors:

- density: the darkness feature scaled linearly between the parchment mean (0) and the ink mean (1), clipped.
  It is graded, so stroke edges and faint ink take intermediate values and thresholds sweep meaningfully;
- colour gate (colour images only): faint ink is a mixture of ink and parchment, so its colour lies on the
  segment between the parchment and ink mean colours. The gate is exp(-d^2 / (2 k^2)), with d the
  Mahalanobis distance (pooled ink and parchment colour covariance) from that segment: ink of any strength
  keeps a gate near 1; paint, far from the segment, goes to 0.

(The first M3 build used the full three-class posterior, which saturated to nearly binary maps.) Drawings in
ink are ink by this model; that is intended (the map is about ink, word regions select text).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CLASSES = ("ink", "parchment", "other")


def odd(n: float) -> int:
    k = max(1, int(round(n)))
    return k if k % 2 else k + 1


def blackhat_relative(v: np.ndarray, kernel_px: float) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(kernel_px),) * 2)
    closed = cv2.morphologyEx(v, cv2.MORPH_CLOSE, k)
    return (closed - v) / np.maximum(closed, 1e-6)


RGB_COLOUR_DIMS = [1, 2]   # a*, b* in features_rgb
GRAY_COLOUR_DIMS: list[int] = []


def features_rgb(rgb: np.ndarray, kernel_px: float) -> tuple[np.ndarray, np.ndarray]:
    """(H, W, 4) features: darkness, a*, b*, L (scaled to about unit range); and the lightness."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lum = lab[..., 0] / 255.0
    f = np.stack([blackhat_relative(lum, kernel_px), (lab[..., 1] - 128) / 128, (lab[..., 2] - 128) / 128,
                  lum], -1)
    return f, lum


def features_gray(v: np.ndarray, kernel_px: float) -> tuple[np.ndarray, np.ndarray]:
    """(H, W, 2) features for a single band in [0, 1]: darkness and value."""
    return np.stack([blackhat_relative(v, kernel_px), v], -1), v


@dataclass
class Gaussian:
    mean: np.ndarray
    cov: np.ndarray

    def loglik(self, x: np.ndarray) -> np.ndarray:
        ci = np.linalg.inv(self.cov)
        d = x - self.mean
        return -0.5 * (np.einsum("ij,jk,ik->i", d, ci, d) + np.linalg.slogdet(self.cov)[1])


@dataclass
class InkModel:
    density_lo: float                  # darkness of parchment (density 0)
    density_hi: float                  # darkness of ink (density 1)
    colour_dims: list[int]             # feature indices used by the colour gate (empty: no gate)
    colour_ink: np.ndarray | None      # mean ink colour
    colour_parchment: np.ndarray | None
    colour_cov_inv: np.ndarray | None  # inverse pooled colour covariance
    gate_k: float                      # gate width in Mahalanobis units
    n_samples: dict[str, int]

    def gate(self, c: np.ndarray) -> np.ndarray:
        m_p, m_i, ci = self.colour_parchment, self.colour_ink, self.colour_cov_inv
        v = m_i - m_p
        t = np.clip(((c - m_p) @ ci @ v) / (v @ ci @ v), 0, 1)
        r = c - (m_p + t[:, None] * v)
        d2 = np.einsum("ij,jk,ik->i", r, ci, r)
        return np.exp(-0.5 * d2 / self.gate_k ** 2)

    def score(self, feats: np.ndarray, chunk: int = 1 << 21) -> np.ndarray:
        h, w, d = feats.shape
        x = feats.reshape(-1, d)
        out = np.empty(len(x), np.float32)
        span = max(self.density_hi - self.density_lo, 1e-9)
        for s in range(0, len(x), chunk):
            xs = x[s:s + chunk]
            dens = np.clip((xs[:, 0] - self.density_lo) / span, 0, 1)
            gate = self.gate(xs[:, self.colour_dims]) if self.colour_dims else 1.0
            out[s:s + chunk] = dens * gate
        return out.reshape(h, w)

    def to_json(self) -> dict:
        t = lambda x: None if x is None else np.asarray(x).tolist()
        return {"density_lo": self.density_lo, "density_hi": self.density_hi, "colour_dims": self.colour_dims,
                "colour_ink": t(self.colour_ink), "colour_parchment": t(self.colour_parchment),
                "colour_cov_inv": t(self.colour_cov_inv), "gate_k": self.gate_k, "n_samples": self.n_samples}


def sample_masks(shape, words: list[dict], darkness: np.ndarray, page: np.ndarray, p: dict):
    """Boolean masks of the three training classes, from L2 word geometry."""
    h, w = shape
    inbox = np.zeros((h, w), np.uint8)
    poly = np.zeros((h, w), np.uint8)
    for r in words:
        cv2.rectangle(inbox, (int(r["box_x"]), int(r["box_y"])),
                      (int(r["box_x"] + r["box_w"]), int(r["box_y"] + r["box_h"])), 1, -1)
        if r["snapped"]:
            cv2.fillPoly(poly, [np.c_[r["polygon_x"], r["polygon_y"]].astype(np.int32)], 1)
    in_poly = (poly > 0) & page
    in_box = (inbox > 0) & page
    ink = in_poly & (darkness >= np.quantile(darkness[in_poly], p["ink_quantile"]))
    parch = in_box & (darkness <= np.quantile(darkness[in_box], p["parchment_quantile"]))
    away = cv2.dilate(inbox, cv2.getStructuringElement(cv2.MORPH_RECT, (odd(2 * p["away_px"]),) * 2)) == 0
    return {"ink": ink, "parchment": parch, "other": away & page}


def draw_samples(feats: np.ndarray, masks: dict[str, np.ndarray], p: dict, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = feats.reshape(-1, feats.shape[-1])
    out = {}
    for c in CLASSES:
        idx = np.flatnonzero(masks[c].ravel())
        if len(idx) < p["min_samples"]:
            raise ValueError(f"too few {c} samples ({len(idx)})")
        idx = np.sort(rng.choice(idx, min(p["samples_per_class"], len(idx)), replace=False))
        out[c] = x[idx].astype(np.float64)
    return out


def fit_samples(samples: dict[str, np.ndarray], p: dict, colour_dims: list[int]) -> InkModel:
    lo, hi = float(samples["parchment"][:, 0].mean()), float(samples["ink"][:, 0].mean())
    mi = mp = cinv = None
    if colour_dims:
        k = len(colour_dims)
        ci, cp = samples["ink"][:, colour_dims], samples["parchment"][:, colour_dims]
        cov = (np.atleast_2d(np.cov(ci.T)) + np.atleast_2d(np.cov(cp.T))) / 2 + np.eye(k) * p["cov_reg"]
        mi, mp, cinv = ci.mean(0), cp.mean(0), np.linalg.inv(cov)
    return InkModel(lo, hi, list(colour_dims), mi, mp, cinv, float(p["gate_k"]),
                    {c: int(len(samples[c])) for c in CLASSES})


def fit(feats: np.ndarray, masks: dict[str, np.ndarray], p: dict, seed: int, colour_dims: list[int]) -> InkModel:
    return fit_samples(draw_samples(feats, masks, p, seed), p, colour_dims)


def page_mask(lum: np.ndarray, p: dict) -> np.ndarray:
    """Pixels on the parchment: lightness above a threshold, largest connected region, holes filled
    (excludes the dark background around the leaf)."""
    m = (lum >= p["min_lightness"]).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (odd(p["open_px"]),) * 2))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    if n <= 1:
        return m > 0
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    region = (lab == big).astype(np.uint8)
    cnts, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(region)
    cv2.drawContours(filled, cnts, -1, 1, -1)
    return filled > 0
