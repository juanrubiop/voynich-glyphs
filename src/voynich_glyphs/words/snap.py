"""Snap registered word boxes to ink (L2 geometry).

The ink proxy is binarised with a threshold chosen per page by Otsu's method over the pixels inside the
registered boxes. Each connected ink component is assigned to the box that holds the largest share of its
area, when that share is large enough; a box's refined rectangle is the bounding box of its components
(clipped to the box grown by a margin) and its polygon their convex hull.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

Rect = tuple[float, float, float, float]


@dataclass
class Snapped:
    rect: Rect                 # x, y, w, h in S1 px
    polygon: np.ndarray        # (n, 2) convex hull in S1 px (pixel-corner coordinates)
    n_components: int
    ink_px: int
    snapped: bool              # False: no qualifying ink; the registered box is kept


def page_threshold(ink: np.ndarray, rects: list[Rect]) -> float:
    """Otsu threshold of the ink proxy over the union of the registered boxes; ink is ``proxy >= t``.
    Otsu runs on 8-bit values (foreground: quantised value > t8), which is proxy >= (t8 + 1) / 255."""
    mask = np.zeros(ink.shape, np.uint8)
    for x, y, w, h in rects:
        mask[max(int(y), 0):max(int(y + h), 0), max(int(x), 0):max(int(x + w), 0)] = 1
    vals = (np.clip(ink[mask > 0], 0, 1) * 255).astype(np.uint8)
    t, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (float(t) + 1.0) / 255.0


def reviewed_snap_ties(boxes: list[dict], spec: dict) -> dict[int, int]:
    """Only direct an equal-fraction component tie between the inspected cross-line pair."""
    if not spec:
        return {}
    neighbor = spec["conflict_box"]
    incumbent = [i for i, b in enumerate(boxes) if b["box_index"] == neighbor["box_index"]
                 and b["it_locus_id"] == neighbor["it_locus_id"] and b["it_word_index"] == neighbor["it_word_index"]
                 and b["box_text"] == neighbor["text"] and b["s1_image_id"] == spec["s1_image_id"]]
    if len(incumbent) != 1:
        raise ValueError("Reviewed cross-line snap competitor differs from the identified source")
    return {i: incumbent[0] for i, b in enumerate(boxes) if b.get("box_source") == "model_fill"
            and b["line_id"] == spec["locus"] and b.get("source_reader") == spec["reader"]
            and b.get("source_word_index") in spec["word_indices"]}


def reviewed_ring_snap(boxes, rules, folio):
    """Return local box positions for the reviewed tie and optional second-pass exclusion."""
    ties, skip = {}, set()
    for r in rules:
        if r["frame"] != folio:
            continue
        target = [i for i, b in enumerate(boxes) if b.get("box_source") == "model_fill" and
                  (b["line_id"], b["source_reader"], b["source_word_index"]) ==
                  (r["locus_id"], r["reader"], r["word_index"])]
        if not target:
            continue
        displaced = next(b for b in r["crossed_boxes"] if b["box_index"] == r["prefer_over_box"])
        match = [i for i, b in enumerate(boxes) if b["box_index"] == displaced["box_index"]
                 and (b["s1_image_id"], b["it_locus_id"], b["it_word_index"]) ==
                 (r["s1_image_id"], displaced["it_locus_id"], displaced["it_word_index"])]
        if len(target) != 1 or len(match) != 1:
            raise ValueError(f"{folio}: reviewed ring tie does not identify a unique source and recipient")
        ties[target[0]] = match[0]
        if not r["attach_orphans"]:
            skip.add(target[0])
    return ties, skip


def snap_page(binary: np.ndarray, rects: list[Rect], p: dict, *, prefer_over=None, skip_attach=()) -> list[Snapped]:
    """Assign every ink component of the page to the box holding the largest share of its area (if that
    share reaches min_inside_fraction), so a component never belongs to two words; then each box's
    components give its refined box (clipped to the box grown by margin_px) and convex-hull polygon."""
    H, W = binary.shape
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA].astype(float)
    best_box = np.full(n, -1)
    best_frac = np.zeros(n)
    for i, (x, y, w, h) in enumerate(rects):
        x0, y0 = int(max(round(x), 0)), int(max(round(y), 0))
        x1, y1 = int(min(round(x + w), W)), int(min(round(y + h), H))
        if x1 <= x0 or y1 <= y0:
            continue
        cnt = np.bincount(lab[y0:y1, x0:x1].ravel(), minlength=n).astype(float)
        frac = np.divide(cnt, area, out=np.zeros(n), where=area > 0)
        better = frac > best_frac
        if prefer_over and i in prefer_over:
            better |= (frac == best_frac) & (best_box == prefer_over[i])
        best_frac[better], best_box[better] = frac[better], i
    ok = (best_frac >= p["min_inside_fraction"]) & (area >= p["min_component_px"])
    ok[0] = False  # background
    # Second pass: components left unassigned but lying mostly within a box grown by attach_margin_px (a
    # gallows head or first letter sticking out of a loose source box) join that box. Long drawing strokes
    # passing near the text have most of their area outside every grown box and stay out.
    g = p["attach_margin_px"]
    if g > 0:
        best2_box = np.full(n, -1)
        best2_frac = np.zeros(n)
        for i, (x, y, w, h) in enumerate(rects):
            if i in skip_attach:
                continue
            x0, y0 = int(max(round(x - g), 0)), int(max(round(y - g), 0))
            x1, y1 = int(min(round(x + w + g), W)), int(min(round(y + h + g), H))
            if x1 <= x0 or y1 <= y0:
                continue
            cnt = np.bincount(lab[y0:y1, x0:x1].ravel(), minlength=n).astype(float)
            frac = np.divide(cnt, area, out=np.zeros(n), where=area > 0)
            better = frac > best2_frac
            if prefer_over and i in prefer_over:
                better |= (frac == best2_frac) & (best2_box == prefer_over[i])
            best2_frac[better], best2_box[better] = frac[better], i
        extra = (~ok) & (best2_frac >= p["attach_min_fraction"]) & (area >= p["min_component_px"])
        extra[0] = False
        best_box = np.where(extra, best2_box, best_box)
        ok |= extra
    members: dict[int, list[int]] = {}
    for c in np.flatnonzero(ok):
        members.setdefault(int(best_box[c]), []).append(int(c))
    out = []
    m = p["margin_px"]
    for i, r in enumerate(rects):
        comps = members.get(i)
        if not comps:
            out.append(Snapped(r, _rect_poly(r), 0, 0, False))
            continue
        x, y, w, h = r
        gx0, gy0 = int(max(np.floor(x - m), 0)), int(max(np.floor(y - m), 0))
        gx1, gy1 = int(min(np.ceil(x + w + m), W)), int(min(np.ceil(y + h + m), H))
        crop = np.isin(lab[gy0:gy1, gx0:gx1], comps)
        ys, xs = np.nonzero(crop)
        if len(xs) == 0:
            out.append(Snapped(r, _rect_poly(r), 0, 0, False))
            continue
        rx0, ry0, rx1, ry1 = xs.min() + gx0, ys.min() + gy0, xs.max() + 1 + gx0, ys.max() + 1 + gy0
        hull = cv2.convexHull(np.c_[xs + gx0, ys + gy0].astype(np.int32)).reshape(-1, 2).astype(float)
        out.append(Snapped((float(rx0), float(ry0), float(rx1 - rx0), float(ry1 - ry0)), hull, len(comps),
                           int(crop.sum()), True))
    return out


def _rect_poly(r: Rect) -> np.ndarray:
    x, y, w, h = r
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)
