"""Unsupervised glyph baseline (SPEC section 5, L5): connected ink components, and components split at minima
of the vertical ink projection."""

from __future__ import annotations

import cv2
import numpy as np


def components(mask: np.ndarray, min_px: int) -> list[np.ndarray]:
    """Connected components (8-connected) of at least ``min_px`` pixels, ordered left to right."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    comps = [(stats[k, cv2.CC_STAT_LEFT], lab == k) for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= min_px]
    return [m for _, m in sorted(comps, key=lambda t: t[0])]


def projection_split(comp: np.ndarray, p: dict) -> list[np.ndarray]:
    """Split a component at columns where the vertical ink projection has a local minimum that is at most
    ``valley_ratio`` of the smaller of the maxima on either side, and pieces at least ``min_width_px`` wide."""
    col = comp.sum(0).astype(float)
    xs = np.nonzero(col)[0]
    if len(xs) == 0:
        return []
    a, b = xs.min(), xs.max() + 1
    prof = cv2.GaussianBlur(col[a:b].reshape(1, -1), (0, 0), p["smooth_px"]).ravel() if b - a > 2 else col[a:b]
    cuts = []
    for i in range(1, len(prof) - 1):
        if prof[i] <= prof[i - 1] and prof[i] < prof[i + 1]:
            lmax, rmax = prof[:i].max(), prof[i + 1:].max()
            if prof[i] <= p["valley_ratio"] * min(lmax, rmax):
                cuts.append(a + i)
    pieces, start = [], a
    for c in cuts + [b]:
        if c - start >= p["min_width_px"] or c == b:
            piece = comp.copy()
            piece[:, :start] = False
            piece[:, c:] = False
            if piece.any():
                pieces.append(piece)
            start = c
    return pieces


def projection_split_axis(comp: np.ndarray, axis: tuple[float, float], p: dict) -> list[np.ndarray]:
    """``projection_split`` along a reading direction ``axis`` (unit dx, dy): the ink is projected onto the
    axis in 1 px bins, cut at the same valleys, and each pixel goes to the piece its projection falls in.
    With axis (1, 0) the result equals ``projection_split``."""
    if axis == (1.0, 0.0):
        return projection_split(comp, p)
    ys, xs = np.nonzero(comp)
    if len(xs) == 0:
        return []
    t = np.floor(xs * axis[0] + ys * axis[1]).astype(int)
    t -= t.min()
    col = np.bincount(t).astype(float)
    a, b = 0, len(col)
    prof = cv2.GaussianBlur(col.reshape(1, -1), (0, 0), p["smooth_px"]).ravel() if b - a > 2 else col
    cuts = []
    for i in range(1, len(prof) - 1):
        if prof[i] <= prof[i - 1] and prof[i] < prof[i + 1]:
            lmax, rmax = prof[:i].max(), prof[i + 1:].max()
            if prof[i] <= p["valley_ratio"] * min(lmax, rmax):
                cuts.append(i)
    pieces, start = [], a
    for c in cuts + [b]:
        if c - start >= p["min_width_px"] or c == b:
            sel = (t >= start) & (t < c)
            if sel.any():
                piece = np.zeros_like(comp, dtype=bool)
                piece[ys[sel], xs[sel]] = True
                pieces.append(piece)
            start = c
    return pieces
