"""Attach recovered writing pieces (L9) to word boxes (L2), all in S1 pixels."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, replace

import numpy as np

from voynich_glyphs.wordink import Band, RingBand


@dataclass
class Piece:
    cand_id: str
    folio: str
    x0: int
    y0: int
    mask: np.ndarray  # (h, w) bool, ink of the piece in its bounding box


@dataclass
class Box:
    word_id: str
    x0: float
    y0: float
    x1: float
    y1: float
    band: Band | RingBand | None = None
    line_id: str | None = None


@dataclass
class Part:
    word_id: str
    cand_id: str
    x0: int
    y0: int
    mask: np.ndarray  # (h, w) bool, the pixels of the piece given to this word, cropped to them


def _eligible(pc: Piece, boxes: list[Box], body: float, p: dict) -> list[int]:
    h, w = pc.mask.shape
    py0, py1, px0, px1 = pc.y0, pc.y0 + h, pc.x0, pc.x0 + w
    pad, gap = p["vertical_pad_body"] * body, p["max_gap_body"] * body
    out = []
    n_px = pc.mask.sum()
    for i, b in enumerate(boxes):
        if max(b.x0 - px1, px0 - b.x1, 0.0) > gap:
            continue
        if b.band is not None:
            band = b.band
            if isinstance(band, RingBand):
                # The same annulus passes through the far side of the diagram. Require proximity
                # in both S1 coordinates before testing radial overlap.
                if max(b.y0 - py1, py0 - b.y1, 0.0) > gap:
                    continue
            else:
                band = replace(band, open_above=False)
            kept = band.keep_components(pc.mask, pc.x0, pc.y0)
            if kept.sum() < p["min_band_share"] * n_px:
                continue
        elif min(py1, b.y1 + pad) - max(py0, b.y0 - pad) < p["min_vertical_overlap"] * h:
            continue
        out.append(i)
    return out


def crop_part(word_id: str, cand_id: str, x0: int, y0: int, m: np.ndarray) -> Part:
    ys, xs = np.nonzero(m)
    return Part(word_id, cand_id, x0 + int(xs.min()), y0 + int(ys.min()),
                m[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy())


def part_hash(part: Part) -> str:
    """Fingerprint the exact S1 pixels seen by the reviewer, including their page offset."""
    header = struct.pack(">4q", part.x0, part.y0, *part.mask.shape)
    return hashlib.sha256(header + np.packbits(part.mask).tobytes()).hexdigest()


def attach(pieces: list[Piece], boxes: list[Box], body: float, p: dict) -> tuple[list[Part], list[dict]]:
    """Parts per word, and one status row per piece: ``attached`` (one word), ``split`` (several) or
    ``unattached`` (no word box close enough on the piece's line)."""
    parts, rows = [], []
    for pc in pieces:
        idx = _eligible(pc, boxes, body, p)
        n_px = int(pc.mask.sum())
        if not idx or n_px == 0:
            rows.append({"cand_id": pc.cand_id, "folio": pc.folio, "n_px": n_px, "status": "unattached",
                         "word_ids": []})
            continue
        ys, xs = np.nonzero(pc.mask)
        X, Y = xs + pc.x0 + 0.5, ys + pc.y0 + 0.5
        d = np.stack([np.hypot(np.maximum.reduce([boxes[i].x0 - X, X - boxes[i].x1, np.zeros_like(X)]),
                               np.maximum.reduce([boxes[i].y0 - Y, Y - boxes[i].y1, np.zeros_like(Y)]))
                      for i in idx])
        owner = np.argmin(d, axis=0)  # ties go to the first eligible box
        counts = np.bincount(owner, minlength=len(idx))
        main = int(np.argmax(counts))
        small = [k for k in range(len(idx)) if 0 < counts[k] < p["min_part_px"]]
        for k in small:
            owner[owner == k] = main
        counts = np.bincount(owner, minlength=len(idx))
        got = []
        for k in np.nonzero(counts)[0]:
            m = np.zeros_like(pc.mask)
            sel = owner == k
            m[ys[sel], xs[sel]] = True
            parts.append(crop_part(boxes[idx[k]].word_id, pc.cand_id, pc.x0, pc.y0, m))
            got.append(boxes[idx[k]].word_id)
        rows.append({"cand_id": pc.cand_id, "folio": pc.folio, "n_px": n_px,
                     "status": "attached" if len(got) == 1 else "split", "word_ids": got})
    return parts, rows


def union_region(x0: int, y0: int, mask: np.ndarray, parts: list[Part]) -> tuple[int, int, np.ndarray, np.ndarray]:
    """The word's own mask and its recovered parts in one region: (x0, y0, union mask, recovered-only mask)."""
    ux0 = min([x0] + [pt.x0 for pt in parts])
    uy0 = min([y0] + [pt.y0 for pt in parts])
    ux1 = max([x0 + mask.shape[1]] + [pt.x0 + pt.mask.shape[1] for pt in parts])
    uy1 = max([y0 + mask.shape[0]] + [pt.y0 + pt.mask.shape[0] for pt in parts])
    union = np.zeros((uy1 - uy0, ux1 - ux0), bool)
    union[y0 - uy0:y0 - uy0 + mask.shape[0], x0 - ux0:x0 - ux0 + mask.shape[1]] = mask
    rec = np.zeros_like(union)
    for pt in parts:
        rec[pt.y0 - uy0:pt.y0 - uy0 + pt.mask.shape[0], pt.x0 - ux0:pt.x0 - ux0 + pt.mask.shape[1]] |= pt.mask
    rec &= ~union
    return ux0, uy0, union | rec, rec
