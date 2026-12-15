"""Refine existing diagram cuts around an enclosed ink contour, retaining the L4 edge partition."""

from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np
import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.glyphs.run import prepare_tasks, unit_record
from voynich_glyphs.glyphs.segment import Model, align, seg_mask


def counter_rims(g, p):
    """Cumulative edge-owned pixel counts around each compact enclosed white component.

    Only connected ink within a local pen width of the hole belongs to its rim. Counting
    intersection with that rim rewards complete loops and penalizes attached rules and flecks.
    """
    padded = np.pad(g.mask, 1)
    _, bg, stats, _ = cv2.connectedComponentsWithStats((~padded).astype(np.uint8), connectivity=4)
    if len(stats) <= 2:
        return None
    depth = cv2.distanceTransform(g.mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    pen = 2 * np.quantile(depth[g.mask], p["pen_depth_quantile"])
    reach = max(1, int(np.ceil(pen * p["rim_pen_widths"])))
    exterior = bg[0, 0]
    ranks = np.pad(g.rank_map, 1, constant_values=-1)
    rims = []
    for lab, (x, y, w, h, area) in enumerate(stats):
        if lab in (0, exterior) or area < p["min_counter_px"] or max(w, h) > p["max_counter_aspect"] * min(w, h):
            continue
        box = np.s_[max(0, y - reach):y + h + reach, max(0, x - reach):x + w + reach]
        hole = bg[box] == lab
        dist = cv2.distanceTransform((~hole).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        near = (dist <= reach) & padded[box]
        # Include only foreground connected to the hole. Nearby detached dots stay outside.
        _, components = cv2.connectedComponents((near | hole).astype(np.uint8), connectivity=8)
        component = components[hole][0]
        owned = ranks[box][near & (components == component)]
        if owned.size:
            rims.append(np.r_[0, np.cumsum(np.bincount(owned, minlength=g.n_edges))])
    return np.array(rims) if rims else None


def preserves_complete_rim(g, before, after):
    """Allow trimming an existing closed loop only while a loop inside the original mask stays closed."""
    def closed(cut):
        mask = seg_mask(g, *cut)
        count, _ = cv2.connectedComponents((~np.pad(mask, 1)).astype(np.uint8), connectivity=4)
        return count > 2

    return not closed(before) or (after[0] >= before[0] and after[1] <= before[1] and closed(after))


def refine_alignment(g, units, widths, gc, p, rims):
    """Move either side of an o-like label by up to a glyph width along its fitted axis."""
    labels = [u["label"] for u in units]
    targets = [k for k, label in enumerate(labels) if label in p["rim_labels"]]
    if not targets or rims is None or len(units) < 2:
        return None
    old = np.r_[0, np.cumsum([len(u["edge_ids"]) for u in units])]
    if [eid for u in units for eid in u["edge_ids"]] != g.edge_ids or np.any(np.diff(old) <= 0):
        return None
    # Augmented, rescued and merge hypotheses may use a different geometry even at
    # identical S1 coordinates. Require an exact replay of every original mask.
    for u, i, j in zip(units, old, old[1:]):
        if (u["region_x0"], u["region_y0"], u["region_w"], u["region_h"]) != (
                g.x0, g.y0, g.mask.shape[1], g.mask.shape[0]):
            return None
        if not np.array_equal(seg_mask(g, i, j), rle.decode(u["rle"], g.mask.shape)):
            return None
    model = Model(widths, gc["width_sigma"], gc["cut_weight"], gc["link_weight"], 0., {})
    rel = np.array([model.width_of(label) for label in labels])
    expect = (g.span_x[:, 1].max() - g.span_x[:, 0].min()) * rel / rel.sum()
    allowed = {b for k in targets for b in (k, k + 1)}
    mass = np.r_[0, np.cumsum(np.bincount(g.rank_map[g.mask], minlength=g.n_edges))]

    def match(i, j):
        intersect = rims[:, j] - rims[:, i]
        union = rims[:, -1] + mass[j] - mass[i] - intersect
        return float(np.max(intersect / union))

    def adjustment(k, i, j):
        if mass[j] == mass[i]:
            return np.inf
        drift = 0.
        if j != old[k + 1]:
            if k + 1 == len(labels) or k + 1 not in allowed:
                return np.inf
            drift = abs(g.cut_x[j] - g.cut_x[old[k + 1]]) / min(expect[k], expect[k + 1])
            if drift > p["max_shift_widths"]:
                return np.inf
        cost = p["boundary_shift_weight"] * drift
        if k in targets:
            cost += p["rim_weight"] * (1 - match(i, j))
        return cost

    proposal = align(g, labels, model, gc["align"], segment_adjustment=adjustment)
    if proposal is None or np.array_equal(proposal.cuts, old):
        return None
    # Require direct improvement on the targeted shapes, independent of the width and cut terms.
    gains = []
    for k in targets:
        before = old[k:k + 2]
        after = proposal.cuts[k:k + 2]
        if np.array_equal(before, after):
            continue
        # A complete o can lose an attached fleck or stroke. Moving it onto a
        # different nearby loop has no independent support from its contour.
        if not preserves_complete_rim(g, before, after):
            return None
        overlap = match(*after)
        if overlap < p["min_rim_iou"]:
            return None
        gains.append(overlap - match(*before))
    if not gains or min(gains) < p["min_rim_iou_gain"]:
        return None
    return proposal


def refine_page(cfg, source_cfg, folio, units, words, widths):
    """Replay the unchanged v3 graph on this folio and replace qualifying reader cuts in row order."""
    p = cfg["cut_quality"]["rings"]
    if folio not in p["folios"]:
        return units, words
    gc = source_cfg["glyphs"]
    eligible = {(w["word_id"], w["method"]) for w in words if w["status"] == "aligned"
                and w["method"] in gc["readers"] and not w.get("recovered_px")}
    by = defaultdict(list)
    for u in units:
        key = u["word_id"], u["method"]
        if key in eligible:
            by[key].append(u)
    by = {key: sorted(us, key=lambda u: u["position"]) for key, us in by.items()
          if len(us) > 1 and any(u["label"] in p["rim_labels"] for u in us)}
    if not by:
        return units, words

    page = [("folio", "=", folio)]
    src = [("source", "=", gc["source"]), ("threshold", "=", gc["threshold"])]
    l2 = pq.read_table(source_cfg.path_of("words") / "words.parquet", filters=page).to_pylist()
    masks = pq.read_table(source_cfg.path_of("ink") / "masks.parquet", filters=page + src).to_pylist()
    edges = defaultdict(list)
    cols = ["word_id", "edge_id", "node_a", "node_b", "path_x", "path_y"]
    for e in pq.read_table(source_cfg.path_of("strokes") / "edges.parquet", columns=cols,
                           filters=page + src + [("pruned", "=", True)]).to_pylist():
        edges[e["word_id"]].append(e)
    tasks = prepare_tasks(source_cfg, l2, {}, {m["word_id"]: m for m in masks}, edges, masks,
                          word_ids={key[0] for key in by})
    replacements, costs = {}, {}
    for task in tasks:
        if task.members:
            continue
        wid = task.word["word_id"]
        rims = {}
        for reader in gc["readers"]:
            us = by.get((wid, reader))
            if not us:
                continue
            g = next((g for g in task.graphs if g.mode == us[0]["reading_mode"]), None)
            if g is None:
                continue
            if g.mode not in rims:
                rims[g.mode] = counter_rims(g, p)
            result = refine_alignment(g, us, widths, gc, p, rims[g.mode])
            if result is None:
                continue
            for k, (u, i, j) in enumerate(zip(us, result.cuts, result.cuts[1:])):
                alt = result.alternatives[k] if k < len(result.alternatives) else []
                rec = unit_record(wid, folio, g, reader, u["position"], seg_mask(g, i, j), u["label"],
                                  u["reader_word_index"], result.costs[k], g.edge_ids[i:j], alt, i, j,
                                  source=u["source"], threshold=u["threshold"],
                                  version=source_cfg.layer_version("l5"), chash=cfg.hash)
                replacements[u["unit_id"]] = {**u, **rec, "layer_version": u["layer_version"]}
            costs[wid, reader] = result.total
    return ([replacements.get(u["unit_id"], u) for u in units],
            [dict(w, total_cost=costs[w["word_id"], w["method"]]) if (w["word_id"], w["method"]) in costs else w
             for w in words])
