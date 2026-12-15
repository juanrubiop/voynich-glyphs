"""Full-resolution crop geometry and fusion of repeated word localizations.

Boxes use half-open pixel corners (x0, y0, x1, y1) throughout this module.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real

import numpy as np

from voynich_glyphs.words.snap import page_threshold, snap_page

Box = tuple[float, float, float, float]
Tile = tuple[int, int, int, int]


def _spans(length: int, size: int, overlap: int) -> list[tuple[int, int]]:
    if length <= 0 or size <= 0 or not 0 <= overlap < size:
        raise ValueError("expected positive image and tile dimensions, and overlap in [0, tile size)")
    if size >= length:
        return [(0, length)]
    # Spread the last tile's excess overlap across the grid. The final edge lands on the page edge.
    travel = length - size
    steps = math.ceil(travel / (size - overlap))
    starts = [i * travel // steps for i in range(steps + 1)]
    return [(start, start + size) for start in starts]


def tiles(width: int, height: int, tile_width: int, tile_height: int, overlap_x: int,
          overlap_y: int) -> list[Tile]:
    """Raster-ordered S1 crops, with at least the requested overlap on each axis."""
    xs = _spans(width, tile_width, overlap_x)
    ys = _spans(height, tile_height, overlap_y)
    return [(x0, y0, x1, y1) for y0, y1 in ys for x0, x1 in xs]


def to_page(tile: Tile, local_xyxy: Sequence[float]) -> Box | None:
    """Map a valid crop-local detection into S1. Malformed or out-of-crop predictions carry no vote."""
    if not isinstance(local_xyxy, Sequence) or len(local_xyxy) != 4:
        return None
    if not all(isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v) for v in local_xyxy):
        return None
    left, top, right, bottom = tile
    x0, y0, x1, y1 = local_xyxy
    if not (0 <= x0 < x1 <= right - left and 0 <= y0 < y1 <= bottom - top):
        return None
    return left + x0, top + y0, left + x1, top + y1


def iou(a: Box, b: Box) -> float:
    """Intersection over union for half-open rectangles."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


@dataclass(frozen=True)
class Vote:
    repeat: int
    box: Box


@dataclass(frozen=True)
class Consensus:
    box: Box
    votes: int              # distinct repeat indices supporting this position
    iou: float              # mean IoU of those predictions with the median box


def consensus(votes: Sequence[Vote], min_iou: float, min_repeats: int) -> Consensus | None:
    """Fuse predictions for one transcribed token across repeats and overlapping crops.

    Around each proposed position, keep the closest mutually compatible prediction from each repeat.
    Prefer the largest repeat quorum, then the tightest group. Two distinct positions with the same
    quorum leave the word unresolved.
    """
    if not (0 < min_iou <= 1) or min_repeats < 1:
        raise ValueError("expected min_iou in (0, 1] and positive min_repeats")
    ordered = sorted(set(votes), key=lambda v: (v.repeat, v.box))
    if len({v.repeat for v in ordered}) < min_repeats:
        return None
    hypotheses = []
    for seed in ordered:
        nearby = sorted(((iou(seed.box, v.box), v) for v in ordered if v.repeat != seed.repeat),
                        key=lambda pair: -pair[0])
        selected = {seed.repeat: seed.box}
        for overlap, vote in nearby:
            if overlap < min_iou:
                break
            if vote.repeat not in selected and all(iou(b, vote.box) >= min_iou for b in selected.values()):
                selected[vote.repeat] = vote.box
        if len(selected) >= min_repeats:
            median = tuple(map(float, np.median(list(selected.values()), axis=0)))
            agreement = sum(iou(b, median) for b in selected.values()) / len(selected)
            hypotheses.append(Consensus(median, len(selected), agreement))

    if not hypotheses:
        return None
    best = max(hypotheses, key=lambda group: (group.votes, group.iou))
    if any(h.votes == best.votes and iou(h.box, best.box) < min_iou for h in hypotheses):
        return None
    return best


def refine_boxes(ink: np.ndarray, boxes: Sequence[Box], snap_cfg: dict, *, prefer_over=None, skip_attach=()) -> list[Box | None]:
    """Snap a page of consensus boxes to full-resolution proxy ink. Drop boxes with no assigned ink.

    Use the existing page Otsu threshold and exclusive component assignment from words.snap so
    a stroke that crosses two adjacent model boxes can only be claimed once.
    """
    if not boxes:
        return []
    rects = [(x0, y0, x1 - x0, y1 - y0) for x0, y0, x1, y1 in boxes]
    binary = (ink >= page_threshold(ink, rects)).astype(np.uint8)
    out = []
    for snapped in snap_page(binary, rects, snap_cfg, prefer_over=prefer_over, skip_attach=skip_attach):
        x, y, w, h = snapped.rect
        out.append((x, y, x + w, y + h) if snapped.snapped else None)
    return out


@dataclass(frozen=True)
class Placement:
    """S1 pixel corners before and after the ink snap and support from distinct model repeats."""
    raw: Box
    refined: Box
    votes: int
    consensus_iou: float


def unique_positions(boxes: dict[int, Box], duplicate_iou: float) -> set[int]:
    """Withhold both token IDs if their proposed ink rectangles nearly coincide."""
    if not 0 < duplicate_iou <= 1:
        raise ValueError("duplicate_iou must be in (0, 1]")
    keep = set(boxes)
    # Sorting by left edge avoids comparing words with no common x span on large pages.
    left_to_right = sorted(boxes.items(), key=lambda item: item[1][0])
    for index, (first, a) in enumerate(left_to_right):
        for second, b in left_to_right[index + 1:]:
            if b[0] >= a[2]:
                break
            if iou(a, b) >= duplicate_iou:
                keep.discard(first)
                keep.discard(second)
    return keep
