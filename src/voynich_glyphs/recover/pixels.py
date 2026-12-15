"""Conserve reviewed S1 ink across reader hypotheses, free units, folio numbers and archived drawings."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import replace

import numpy as np

from voynich_glyphs import rle
from voynich_glyphs.glyphs.baseline import components
from voynich_glyphs.recover.attach import Part, part_hash


def overlap_views(ax, ay, a, bx, by, b):
    """Two S1 masks clipped to their common rectangle, as writable views."""
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + a.shape[1], bx + b.shape[1]), min(ay + a.shape[0], by + b.shape[0])
    if x0 < x1 and y0 < y1:
        return (a[y0-ay:y1-ay, x0-ax:x1-ax], b[y0-by:y1-by, x0-bx:x1-bx])
    return None


def remove_from_word(mask, x0, y0, removed):
    """Remove rejected ink even where it was already inside an L2 word's original L3 mask."""
    changed = False
    for part in removed:
        views = overlap_views(x0, y0, mask, part.x0, part.y0, part.mask)
        if views is not None:
            own, rejected = views
            if (own & rejected).any():
                own &= ~rejected
                changed = True
    return changed


def _unit_coverage(parts, units):
    """Union the actual S1 masks across readers, including units assigned to a neighbouring merge member."""
    if not parts:
        return {}
    x0, y0 = min(p.x0 for p in parts), min(p.y0 for p in parts)
    x1 = max(p.x0 + p.mask.shape[1] for p in parts)
    y1 = max(p.y0 + p.mask.shape[0] for p in parts)
    requested = np.zeros((y1-y0, x1-x0), bool)

    def crop(p, canvas):
        return canvas[p.y0-y0:p.y0-y0+p.mask.shape[0], p.x0-x0:p.x0-x0+p.mask.shape[1]]

    for p in parts:
        crop(p, requested)[:] |= p.mask
    covered = np.zeros_like(requested)
    for u in units:
        if u["x_min"] is None:
            continue
        left, top = max(x0, int(u["x_min"])), max(y0, int(u["y_min"]))
        right, bottom = min(x1, int(u["x_max"])), min(y1, int(u["y_max"]))
        if left >= right or top >= bottom or not requested[top-y0:bottom-y0, left-x0:right-x0].any():
            continue
        unit = rle.decode(u["rle"], (u["region_h"], u["region_w"]))
        page, ink = overlap_views(x0, y0, covered, u["region_x0"], u["region_y0"], unit)
        page |= ink
    return {(p.cand_id, p.word_id): p.mask & crop(p, covered) for p in parts}


def retain_word_ink(ordinary, units, words, cfg, rc):
    """Keep ordinary L3 ink of altered words outside every post-refit glyph hypothesis.

    A refit can leave a word without a reader alignment. Its remaining components can be
    smaller than the L5 baseline cutoff, even where a reader covered them before review.
    """
    lookup = defaultdict(list)
    for u in units:
        if u["folio"] in ordinary:
            lookup[u["folio"]].append(u)
    if not ordinary:
        return
    gc = cfg["glyphs"]
    common = {"method": "retained_word_ink", "source": gc["source"], "threshold": float(gc["threshold"]),
              "layer_version": rc["layer_version"], "config_hash": cfg.hash}
    for folio, originals in ordinary.items():
        covered = _unit_coverage(originals, lookup[folio])
        for p in originals:
            residual = p.mask & ~covered[p.cand_id, p.word_id]
            parts = components(residual, 1) if residual.any() else []
            if not parts:
                continue
            word = {**common, "folio": folio, "word_id": p.word_id}
            words.append({**word, "status": "aligned", "n_units": len(parts), "n_edges": 0,
                          "total_cost": None, "alignment_kind": None})
            for position, m in enumerate(parts):
                ys, xs = np.nonzero(m)
                x, y = int(xs.min()), int(ys.min())
                crop = m[y:ys.max()+1, x:xs.max()+1]
                fragment = Part(p.word_id, "", p.x0+x, p.y0+y, crop)
                # The region and complete S1 mask distinguish two components of equal area.
                key = f"{p.word_id}|retained_word_ink|{part_hash(fragment)}|{rc['layer_version']}"
                uid = hashlib.sha256(key.encode()).hexdigest()[:16]
                units.append({**word, "unit_id": uid, "position": position, "label": None, "family": None,
                              "member": None, "reader_word_index": None, "edge_ids": [], "cost": None,
                              "alt_cut_after": [], "region_x0": fragment.x0, "region_y0": fragment.y0,
                              "region_w": crop.shape[1], "region_h": crop.shape[0], "rle": rle.encode(crop),
                              "x_min": float(fragment.x0), "x_max": float(fragment.x0 + crop.shape[1]),
                              "y_min": float(fragment.y0), "y_max": float(fragment.y0 + crop.shape[0]),
                              "axis_dx": 1.0, "axis_dy": 0.0, "reading_mode": "x", "axis_min": 0.0,
                              "axis_max": float(crop.shape[1]), "area": int(crop.sum())})


def reviewed_pieces(pieces, routes, units, readers, provenance):
    """Partition each source mask exactly once and keep the original candidate on all output fragments."""
    by_candidate, reader_units, by_page = defaultdict(list), defaultdict(list), defaultdict(list)
    for route in routes:
        by_candidate[route.folio, route.part.cand_id].append(route)
        by_page[route.folio].append(route)
    for u in units:
        if u["method"] in readers and u["folio"] in by_page:
            reader_units[u["folio"]].append(u)
    reader_masks = {}
    for folio, page_routes in by_page.items():
        reader_masks[folio] = _unit_coverage(
            [r.part for r in page_routes if r.recipient is not None], reader_units[folio])

    normal, numbers, archived, decisions = [], [], [], []
    counts = dict.fromkeys(("candidates", "free", "folio_number", "reader", "reader_residual",
                            "initially_unattached", "excluded_drawing"), 0)
    for pc in pieces:
        assignments = by_candidate.get((pc.folio, pc.cand_id))
        area = int(pc.mask.sum())
        counts["candidates"] += area
        if not assignments:
            normal.append(pc)
            counts["initially_unattached"] += area
            counts["free"] += area
            continue
        seen = np.zeros_like(pc.mask)
        free_mask = np.zeros_like(pc.mask)
        folio_mask = np.zeros_like(pc.mask)
        for route in assignments:
            p = route.part
            ink = p.mask
            h, w = ink.shape
            y, x = p.y0 - pc.y0, p.x0 - pc.x0
            region = np.s_[y:y+h, x:x+w]
            if ((seen[region] & ink).any() or (ink & ~pc.mask[region]).any()):
                raise ValueError(f"{pc.cand_id}: reviewed routes overlap or add pixels")
            seen[region] |= ink
            n = int(ink.sum())
            reader_px = 0
            free_px = 0
            if route.recipient is not None:
                reader_mask = reader_masks[pc.folio][pc.cand_id, p.word_id]
                reader_px = int(reader_mask.sum())
                free_mask[region] |= ink & ~reader_mask
                free_px = n - reader_px
                counts["reader_residual"] += free_px
            elif route.route == "free":
                free_mask[region] |= ink
                free_px = n
            elif route.route == "folio_number":
                folio_mask[region] |= ink
                counts["folio_number"] += n
            elif route.route == "excluded_drawing":
                counts["excluded_drawing"] += n
            else:
                raise ValueError(f"Unknown route {route.route}")
            counts["reader"] += reader_px
            counts["free"] += free_px
            row = {**provenance, "folio": pc.folio, "cand_id": pc.cand_id, "word_id": p.word_id,
                   "part_hash": route.part_hash, "reason": route.reason, "votes": route.votes,
                   "region_x0": p.x0, "region_y0": p.y0, "region_w": w, "region_h": h,
                   "n_px": n, "rle": rle.encode(ink)}
            if route.route == "excluded_drawing":
                archived.append(row)
            decisions.append({**row, "route": route.route, "recipient": route.recipient,
                              "reader_px": reader_px, "free_px": free_px})
        if not np.array_equal(seen, pc.mask):
            raise ValueError(f"{pc.cand_id}: reviewed routes do not partition the source mask")
        if free_mask.any():
            normal.append(replace(pc, mask=free_mask))
        if folio_mask.any():
            numbers.append(replace(pc, mask=folio_mask))
    return normal, numbers, decisions, archived, counts
