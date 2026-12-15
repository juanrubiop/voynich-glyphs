"""Retry a missing reader alignment with alternate S1 thresholds, graph pruning and word bounds.

Each successful retry accounts for the complete reader sequence (including split and merge
alignments). A small stroke count alone can come from an empty, misplaced or clipped box.
Require substantial ink for each glyph and a plausible segmentation across the registered box.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import cv2
import numpy as np
import pyarrow.parquet as pq

from voynich_glyphs.glyphs.faint_anchor import line_initial_graphs, one_sign_per_cut
from voynich_glyphs.glyphs.faint_box import box_graphs
from voynich_glyphs.glyphs.run import prepare_tasks, unit_record, word_record
from voynich_glyphs.glyphs.segment import align, seg_mask


# If all retries fail, report the last check reached by any candidate.
CHECKS = ("no_graph", "partial_sequence", "too_few_edges", "box_span", "box_end", "off_line", "alignment_span",
          "alignment_cost", "small_unit", "fragmented_unit", "off_line_unit", "between_words",
          "overlapping_units", "split_component", "accepted")


def _box_geometry(graph, words):
    """Project the registered box corners into the mask's reading and normal coordinates."""
    along, normal = [], []
    dx, dy = graph.axis
    for w in words:
        x = w["box_x"] - graph.x0
        y = w["box_y"] - graph.y0
        width, height = w["box_w"], w["box_h"]
        xs = np.array([x, x + width, x + width, x])
        ys = np.array([y, y, y + height, y + height])
        along.extend(graph.proj(xs, ys))
        normal.extend(ys * dx - xs * dy)
    return min(along), max(along), min(normal), max(normal)


def _fit(graph, labels, members, model, glyphs_cfg, policy, page_height):
    if graph.n_edges < len(labels):
        return "too_few_edges", None
    left, right, low, high = _box_geometry(graph, members)
    span = right - left
    ink_lo, ink_hi = graph.span_x[:, 0].min(), graph.span_x[:, 1].max()
    ink_span = ink_hi - ink_lo
    if ink_span < policy["min_ink_to_box_span"] * span:
        return "box_span", None
    centre = (left + right) / 2
    reach = policy["min_end_reach"] * span
    if ink_lo > centre - reach or ink_hi < centre + reach:
        return "box_end", None
    ys, xs = np.nonzero(graph.mask)
    dx, dy = graph.axis
    normal = ys * dx - xs * dy
    if (abs(np.median(normal) - (high + low) / 2) > policy["max_ink_normal_offset"] * (high - low)
            or np.ptp(normal) + 1 > policy["max_ink_height_to_page"] * page_height):
        return "off_line", None
    fit = align(graph, labels, model, glyphs_cfg["align"])
    if fit is None:
        return "alignment_span", None
    if fit.total / len(labels) > policy["max_mean_cost"]:
        return "alignment_cost", None

    last = None
    for i, j in zip(fit.cuts, fit.cuts[1:]):
        unit = seg_mask(graph, i, j)
        ys, xs = np.nonzero(unit)
        if not len(xs) or len(xs) < policy["min_unit_area_px"]:
            return "small_unit", None
        along = graph.proj(xs.astype(float), ys.astype(float))
        lo, hi = along.min(), along.max() + 1
        normal = ys * dx - xs * dy
        height = np.ptp(normal) + 1
        if hi - lo < policy["min_unit_span_px"] or height < policy["min_unit_height_px"]:
            return "small_unit", None
        # A forced assignment can join similarly sized fragments from different text rows.
        # Keep detached marks when one connected body still accounts for most of the glyph.
        _, _, stats, _ = cv2.connectedComponentsWithStats(unit.astype(np.uint8), connectivity=8)
        if stats[1:, cv2.CC_STAT_AREA].max() < policy["min_largest_component_fraction"] * len(xs):
            return "fragmented_unit", None
        if abs(normal.mean() - (high + low) / 2) > policy["max_unit_normal_offset"] * (high - low):
            return "off_line_unit", None
        if last is not None:
            if lo - last[1] > policy["max_unit_gap_to_box_height"] * (high - low):
                return "between_words", None
            overlap = min(last[1], hi) - max(last[0], lo)
            smaller_span = min(last[1] - last[0], hi - lo)
            if np.mean(along) <= last[2] or overlap > policy["max_adjacent_overlap"] * smaller_span:
                return "overlapping_units", None
        last = lo, hi, np.mean(along)
    return "accepted", fit


def _records(task, rd, graph, fit, variant_name, provenance):
    labels, indices, kind = task.sequences[rd]
    w = task.word
    units = []
    counts = Counter()
    for pos, (label, idx, i, j) in enumerate(zip(labels, indices, fit.cuts, fit.cuts[1:])):
        mask = seg_mask(graph, i, j)
        wid = w["word_id"]
        if task.members:
            wid = max(task.members, key=lambda member: np.count_nonzero(member[1] & mask))[0]
        counts[wid] += 1
        alts = fit.alternatives[pos] if pos < len(fit.alternatives) else []
        units.append(unit_record(wid, w["folio"], graph, rd, pos, mask, label, idx, fit.costs[pos],
                                 graph.edge_ids[i:j], alts, i, j, **provenance))
    ids = [wid for wid, _ in task.members] if task.members else [w["word_id"]]
    status = f"aligned_faint_{variant_name}"
    words = [word_record(wid, w["folio"], rd, status, counts[wid], graph.n_edges, fit.total, kind,
                         **provenance) for wid in ids]
    return units, words


def rescue_page(cfg, source_cfg, folio, targets, trans, model, *, extra_edges=None, page_units=None):
    """Return additional L5 units, replacement word statuses and one audit row per target.

    The caller supplies only reader identities absent from both baseline builds. No fitting uses
    rescued units. Edges from the registered-box variant are emitted into ``extra_edges``.
    """
    targets = set(targets)
    gc, p = cfg["glyphs"], cfg["faint"]
    source = gc["source"]
    page_filter = [("folio", "=", folio)]
    src_filter = [*page_filter, ("source", "=", source)]
    words = pq.read_table(source_cfg.path_of("words") / "words.parquet", filters=page_filter).to_pylist()
    by_id = {w["word_id"]: w for w in words}
    linked = defaultdict(set)
    for w in words:
        for rd in gc["readers"]:
            for index in w[f"{rd.lower()}_word_indices"]:
                key = rd, w[f"{rd.lower()}_locus_id"], index
                if key in targets:
                    linked[key].add(w["word_id"])
    word_ids = {wid for group in linked.values() for wid in group}
    audit = {key: dict(folio=folio, reader=key[0], locus_id=key[1], word_index=key[2],
                       status="missing", reason="no_graph", threshold=None, pruned=None, variant=None)
             for key in sorted(targets)}
    if not word_ids:
        return [], [], list(audit.values())
    masks = defaultdict(dict)
    for row in pq.read_table(source_cfg.path_of("ink") / "masks.parquet", filters=src_filter).to_pylist():
        masks[row["threshold"]][row["word_id"]] = row
    edges = defaultdict(lambda: defaultdict(list))
    for row in pq.read_table(source_cfg.path_of("strokes") / "edges.parquet",
                             columns=["word_id", "edge_id", "path_x", "path_y", "node_a", "node_b",
                                      "pruned", "threshold"],
                             filters=[*src_filter, ("word_id", "in", list(word_ids))]).to_pylist():
        edges[row["threshold"], row["pruned"]][row["word_id"]].append(row)

    units, statuses = [], []
    outstanding = targets.copy()
    chash = cfg.hash
    band_masks = list(masks[cfg["strokes"]["band"]["threshold"]].values())
    page_height = np.median([min(w["box_w"], w["box_h"]) for w in words])
    # Existing L4 alternatives use the original L2 polygon; only the last variant revisits
    # ink in the registered rectangle when snapping retained a fragment of the word.
    variants = [(v["threshold"], v["pruned"], "pruned" if v["pruned"] else "raw") for v in p["variants"]]
    variants.extend((thr, True, "registered_box") for thr in p.get("registered_box", {}).get("thresholds", []))
    variants.extend((thr, True, "line_initial_anchor") for thr in p.get("line_initial_anchor", {}).get("thresholds", []))
    saved_edges = {}
    for threshold, pruned, variant_name in variants:
        if not outstanding:
            break
        graph_rows = edges[threshold, pruned]
        mask_rows = masks[threshold]
        candidate_ids = {wid for key in outstanding for wid in linked[key]}
        new_edges = {}
        augment = None
        anchors = {}
        if variant_name in ("registered_box", "line_initial_anchor"):
            if variant_name == "line_initial_anchor":
                anchors = line_initial_graphs(cfg, source_cfg, folio, words, outstanding, trans, units,
                                                 threshold, page_units=page_units)
                boxes = {wid: candidate[0] for wid, candidate in anchors.items()}
            else:
                boxes = box_graphs(cfg, source_cfg, folio, words, candidate_ids, threshold, band_masks)
            candidate_ids.intersection_update(boxes)
            new_edges = {e["edge_id"]: e for _, _, _, rows in boxes.values() for e in rows}
            graph_rows = {}
            mask_rows = masks[gc["threshold"]]

            def augment(w, _x, _y, _mask):
                return boxes[w["word_id"]]

        tasks = prepare_tasks(cfg, words, trans, mask_rows, graph_rows, band_masks,
                              word_ids=candidate_ids, augment=augment)
        for task in tasks:
            w = task.word
            members = [by_id[wid] for wid, _ in task.members] if task.members else [w]
            box_anchor = anchors.get(w["word_id"])
            if box_anchor and task.members:
                continue
            for rd, (labels, indices, _) in task.sequences.items():
                anchor = box_anchor[1].get(rd) if box_anchor else None
                if box_anchor and not anchor:
                    continue
                keys = {(rd, w[f"{rd.lower()}_locus_id"], i) for i in indices}
                pending = keys & outstanding
                if not pending:
                    continue
                choices = []
                reason = "partial_sequence"
                member_ids = {wid for wid, _ in task.members} if task.members else {w["word_id"]}
                if pending == keys and all(linked[k] == member_ids for k in keys):
                    graphs = [anchor[0]] if anchor else task.graphs
                    support = [anchor[1]] if anchor else members
                    outcomes = [_fit(g, labels, support, model, gc, p, page_height) for g in graphs]
                    if anchor and outcomes[0][1] and not one_sign_per_cut(graphs[0], outcomes[0][1]):
                        outcomes = [("split_component", None)]
                    choices = [(fit, g) for (_, fit), g in zip(outcomes, graphs) if fit is not None]
                    reason = max((reason for reason, _ in outcomes), key=CHECKS.index)
                for key in pending:
                    if CHECKS.index(reason) >= CHECKS.index(audit[key]["reason"]):
                        audit[key].update(reason=reason, threshold=threshold, pruned=pruned, variant=variant_name)
                if choices:
                    fit, graph = min(choices, key=lambda c: c[0].total)
                    provenance = dict(source=source, threshold=threshold, version=cfg.layer_version("l5"), chash=chash)
                    us, ws = _records(task, rd, graph, fit, variant_name, provenance)
                    if new_edges:
                        saved_edges.update((eid, new_edges[eid]) for u in us for eid in u["edge_ids"])
                    units.extend(us)
                    statuses.extend(ws)
                    outstanding.difference_update(pending)
                    for key in pending:
                        audit[key]["status"] = "rescued"
                        if anchor:
                            audit[key]["anchor_evidence"] = anchor[2]
    if extra_edges is not None:
        extra_edges.extend(saved_edges.values())
    return units, statuses, list(audit.values())
