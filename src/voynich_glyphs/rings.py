"""Circle fits shared by the L4 text bands and L5 reading coordinates (S1 pixels)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from voynich_glyphs.config import Config, deep_merge


@dataclass(frozen=True)
class PageLayout:
    axis: dict
    circular_band: bool
    reading_frame_model: bool

    @classmethod
    def from_config(cls, cfg: Config, folio: str) -> PageLayout:
        """Resolve the L4 band and L5 reading settings together for this S1 frame."""
        gc = cfg["glyphs"]
        diagram = cfg.data.get("diagram_text", {})
        options = diagram if folio in diagram.get("folios", ()) else {}
        return cls(deep_merge(gc["axis"], options.get("axis", {})),
                   options.get("circular_band", cfg["strokes"]["band"].get("circular", False)),
                   options.get("reading_frame_model", gc.get("reading_frame_model", False)))


def fit_circle(pts: np.ndarray) -> tuple[float, float, float] | None:
    """Algebraic (Kasa) least-squares circle through (n, 2) points."""
    if len(pts) < 3:
        return None
    x, y = pts[:, 0], pts[:, 1]
    A = np.c_[x, y, np.ones_like(x)]
    sol, *_ = np.linalg.lstsq(A, x ** 2 + y ** 2, rcond=None)
    cx, cy = sol[0] / 2, sol[1] / 2
    r2 = sol[2] + cx ** 2 + cy ** 2
    return (float(cx), float(cy), float(np.sqrt(r2))) if r2 > 0 else None


def rings(words: list[dict], min_words: int) -> tuple[dict, dict]:
    """Per (folio, locus) circle for circular loci, and per folio a centre (median of its rings' centres)."""
    by = defaultdict(list)
    for w in words:
        if (w["locus_type"] or "")[:1] == "C" and w["line_id"]:
            by[(w["folio"], w["line_id"])].append((w["x"] + w["w"] / 2, w["y"] + w["h"] / 2))
    circ = {}
    for k, pts in by.items():
        if len(pts) >= min_words:
            c = fit_circle(np.array(pts))
            if c is not None:
                circ[k] = c
    centres = defaultdict(list)
    for (folio, _), (cx, cy, _) in circ.items():
        centres[folio].append((cx, cy))
    return circ, {f: tuple(np.median(np.array(v), axis=0)) for f, v in centres.items()}
