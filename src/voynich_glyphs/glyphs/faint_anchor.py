"""Locate a missing initial paragraph word immediately before a measured L10 word sequence."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.glyphs.faint_box import _edges, _page_map
from voynich_glyphs.glyphs.segment import build


@dataclass
class Prediction:
    left: float                  # expected word bounds from following words' widths and gaps
    right: float
    height: float                # typical body height of anchors
    intercept: float
    slope: float
    next_left: float

    def ordinate(self, x):
        return self.intercept + self.slope * x


def _xy(unit):
    ys, xs = np.nonzero(rle.decode(unit["rle"], (unit["region_h"], unit["region_w"])))
    return xs + unit["region_x0"], ys + unit["region_y0"]


def _prediction(groups, n_labels, p):
    """Fit the writing line to S1 mask medians and extrapolate one word before the first anchor."""
    centres, widths, heights, limits = [], [], [], []
    for group in groups:
        xs, ys = (np.concatenate(a) for a in zip(*map(_xy, group)))
        centre = np.median(xs), np.median(ys)
        centres.append(centre)
        heights.append(np.ptp(np.percentile(ys, p["height_percentiles"])) + 1)
        limits.append((xs.min(), xs.max() + 1))
        widths.append((xs.max() - xs.min() + 1) / len(group))
    gaps = [b[0] - a[1] for a, b in zip(limits, limits[1:])]
    if min(gaps) <= 0:
        return None
    xs, ys = np.array(centres).T
    slope, intercept = np.polyfit(xs, ys, 1)
    height = float(np.median(heights))
    if (abs(np.degrees(np.arctan(slope))) > p["max_slope_deg"]
            or max(abs(ys - (slope * xs + intercept))) > p["max_line_residual"] * height):
        return None
    next_left = float(limits[0][0])
    right = next_left - np.median(gaps)
    return Prediction(right - n_labels * np.median(widths), right, height, intercept, slope, next_left)


def _window(prediction, shape, p):
    """Wide enough to see adjacent competing groups, with guard pixels beyond both ends."""
    height = prediction.height
    pad = p["search_margin_heights"] * height
    x0 = max(0, int(np.floor(prediction.left - pad)))
    x1 = min(shape[1], int(np.ceil(prediction.next_left + pad)))
    ys = prediction.ordinate(np.array([x0, x1]))
    y0 = max(0, int(np.floor(ys.min() - pad)))
    y1 = min(shape[0], int(np.ceil(ys.max() + pad)))
    return x0, y0, x1, y1


def _ownership(rows, word_id, bounds):
    x0, y0, x1, y1 = bounds
    foreign = np.zeros((y1 - y0, x1 - x0), bool)
    same_box = []
    for u in rows:
        # Keep each same-box hypothesis separately, including any pixels falling outside the search window.
        same = u.get("word_id") == word_id
        if not same and (u["x_min"] >= x1 or u["x_max"] <= x0 or u["y_min"] >= y1 or u["y_max"] <= y0):
            continue
        xs, ys = _xy(u)
        xs, ys = xs - x0, ys - y0
        ok = (xs >= 0) & (xs < x1 - x0) & (ys >= 0) & (ys < y1 - y0)
        if same:
            same_box.append((xs[ok], ys[ok], len(xs)))
        else:
            foreign[ys[ok], xs[ok]] = True
    return foreign, same_box


def isolated_signs(prob, threshold, bounds, prediction, word, n_labels, foreign, same_box, policy, p):
    """Find one isolated group on the predicted line after competing S1 ownership is removed.

    Each component must have a body on the line. A second eligible group, clipped evidence at
    the boundary of the search, or an incompatible previous hypothesis prevents relocation.
    """
    x0, y0, x1, y1 = bounds
    height = prediction.height
    binary = prob[y0:y1, x0:x1] >= threshold
    _, source_cc = cv2.connectedComponents(binary.astype(np.uint8))
    truncated = np.unique(np.r_[source_cc[0], source_cc[-1], source_cc[:, 0], source_cc[:, -1]])
    # A heavily claimed component can leave letter-like rim fragments after subtraction.
    sizes = np.bincount(source_cc.ravel())
    _, cc, stats, centres = cv2.connectedComponentsWithStats((binary & ~foreign).astype(np.uint8))
    pieces = []
    for idx, (x, y, w, h, area) in enumerate(stats[1:], 1):
        cx, cy = centres[idx] + [x0, y0]
        if (cx >= prediction.next_left or area < policy["min_unit_area_px"]
                or abs(cy - prediction.ordinate(cx)) > p["max_component_offset"] * height):
            continue
        if x == 0 or y == 0 or x + w == x1 - x0 or y + h == y1 - y0:
            return None
        original = source_cc[cc == idx][0]
        if original in truncated:
            return None
        if area < p["min_unclaimed_fraction"] * sizes[original]:
            continue
        pieces.append((x, x + w, idx))
    groups = []
    for left, right, idx in sorted(pieces):
        if not groups or left - end > p["component_gap_heights"] * height:
            groups.append([])
            end = right
        else:
            end = max(end, right)
        groups[-1].append(idx)
    # A missing line-initial word should be the only sufficiently large cluster before its
    # immediate known successor; multiple clusters would introduce an unobserved separator.
    if len(groups) != 1 or len(groups[0]) != n_labels:
        return None
    mask = np.isin(cc, groups[0])
    ys, xs = np.nonzero(mask)
    xs, ys = xs + x0, ys + y0
    gap = prediction.next_left - (xs.max() + 1)
    spread = (xs.max() - xs.min() + 1) / (prediction.right - prediction.left)
    if not (0 < gap <= p["max_word_gap_heights"] * height and p["width_ratio"][0] <= spread <= p["width_ratio"][1]):
        return None
    inside = ((xs >= word["box_x"]) & (xs < word["box_x"] + word["box_w"])
              & (ys >= word["box_y"]) & (ys < word["box_y"] + word["box_h"]))
    if not p["old_box_fraction"][0] <= inside.mean() <= p["old_box_fraction"][1]:
        return None
    support = [int(mask[y, x].sum()) for x, y, _ in same_box]
    if any(n < p["min_same_box_support"] * size for n, (_, _, size) in zip(support, same_box)):
        return None
    evidence = dict(same_box_pixels=[size for _, _, size in same_box], retained_same_box_pixels=support,
                    overlapped_foreign_pixels=int(np.count_nonzero(foreign & mask)),
                    unclaimed_component_areas=[int(stats[i, cv2.CC_STAT_AREA]) for i in groups[0]])
    return mask, evidence


def _agree_on_group(proposals):
    """Only readers independently finding this exact physical group may align to it."""
    masks = set()
    for (x, y, mask), _, _ in proposals.values():
        ys, xs = np.nonzero(mask)
        tight = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        masks.add((x + xs.min(), y + ys.min(), tight.shape, np.packbits(tight).tobytes()))
    return len(masks) == 1


def _disjoint_boxes(proposals):
    """Refuse both initial boxes when distinct anchored predictions claim the same S1 ink."""
    owners, conflicts = {}, set()
    for wid, (region, _) in proposals.items():
        x, y, mask, _ = region
        ys, xs = np.nonzero(mask)
        for pixel in zip(xs + x, ys + y):
            other = owners.setdefault(pixel, wid)
            if other != wid:
                conflicts.update((wid, other))
    return {wid: proposal for wid, proposal in proposals.items() if wid not in conflicts}

def _saved_anchor_units(source, folio, readers):
    cols = ["method", "rle", "region_x0", "region_y0", "region_w", "region_h",
            "x_min", "x_max", "y_min", "y_max"]
    l10 = source.path_of("processed") / "l10"
    page = [("folio", "=", folio)]
    previous = pq.read_table(l10 / "units.parquet", columns=["word_id", "reader_word_index", *cols],
                             filters=[*page, ("method", "in", readers)]).to_pylist()
    free = pq.read_table(l10 / "free_units.parquet", columns=cols, filters=page).to_pylist()
    return previous, free


def line_initial_graphs(cfg, source, folio, words, targets, trans, occupied, threshold, *, page_units=None):
    """Anchor a missing word using this build's readers or the side build's saved L10 units."""
    p = cfg["faint"]["line_initial_anchor"]
    if p["anchor_count"] < 2:
        raise ValueError("A line prediction needs at least two following words")
    readers = cfg["glyphs"]["readers"]
    by_line = defaultdict(list)
    for w in words:
        by_line[w["line_id"]].append(w)
    reference = []
    for ws in by_line.values():
        ws = sorted(ws, key=lambda w: w["order_in_line"])
        w = ws[0]
        if (w["order_in_line"] != 0 or (w["locus_type"] or "")[:1] != "P" or len(ws) <= p["anchor_count"]
                or any(u["word_id"] == w["word_id"] for u in occupied)):
            continue
        following = ws[1:p["anchor_count"] + 1]
        rds = []
        for rd in readers:
            prefix = rd.lower()
            lid = w[f"{prefix}_locus_id"]
            if ((rd, lid, 0) in targets and all(
                    ww[f"{prefix}_alignment"] == "1:1" and ww[f"{prefix}_locus_id"] == lid
                    and ww[f"{prefix}_word_indices"] == [i] for i, ww in enumerate([w, *following]))):
                rds.append(rd)
        if rds:
            reference.append((w, following, rds))
    if not reference:
        return {}
    if page_units is None:
        previous, free = _saved_anchor_units(source, folio, readers)
    else:
        previous, free = page_units, []
    competing = previous + free + occupied
    by_box = defaultdict(list)
    for u in previous:
        by_box[u["word_id"], u["method"]].append(u)
    prob = _page_map(source.path_of("ink"), folio)
    out = {}
    for w, following, rds in reference:
        wid = w["word_id"]
        proposals = {}
        for rd in rds:
            groups = [by_box[ww["word_id"], rd] for ww in following]
            n = len(trans[rd, w[f"{rd.lower()}_locus_id"], 0]["sta_glyphs"])
            if n < p["min_signs"] or not all(
                    group and all(u["reader_word_index"] == i for u in group)
                    for i, group in enumerate(groups, start=1)):
                continue
            pred = _prediction(groups, n, p)
            if pred is None:
                continue
            bounds = _window(pred, prob.shape, p)
            x, y, x1, y1 = bounds
            if x1 <= x or y1 <= y:
                continue
            foreign, own = _ownership(competing, wid, bounds)
            candidate = isolated_signs(prob, threshold, bounds, pred, w, n, foreign, own, cfg["faint"], p)
            if candidate is None:
                continue
            mask, evidence = candidate
            proposals[rd] = (x, y, mask), pred, evidence
        if not _agree_on_group(proposals):
            continue
        # Identical S1 masks can have different region padding. Store the shared paths once
        # in the first accepted frame; fit each reader using its own measured line and extent.
        region = next(iter(proposals.values()))[0]
        x, y, mask = region
        rows = _edges(cfg, w, region, threshold, variant="line_initial_anchor")
        readers_by_box = {}
        for rd, (_, pred, evidence) in proposals.items():
            support_rect = dict(box_x=pred.left, box_w=pred.right - pred.left,
                                box_y=pred.ordinate((pred.left + pred.right) / 2) - pred.height / 2, box_h=pred.height)
            axis_norm = np.hypot(1, pred.slope)
            graph = build(wid, x, y, mask, rows, (1 / axis_norm, pred.slope / axis_norm))
            if graph is not None:
                graph.mode = "line_initial_anchor"
                evidence.update(anchor_reader=rd, anchor_word_ids=[ww["word_id"] for ww in following],
                                predicted_box=support_rect)
                readers_by_box[rd] = graph, support_rect, evidence
        if readers_by_box:
            out[wid] = (x, y, mask, rows), readers_by_box
    return _disjoint_boxes(out)


def one_sign_per_cut(graph, alignment):
    """A relocated cut must own exactly one whole visible component."""
    _, components = cv2.connectedComponents(graph.mask.astype(np.uint8))
    for i, j in zip(alignment.cuts, alignment.cuts[1:]):
        members = (graph.rank_map >= i) & (graph.rank_map < j)
        ids = np.unique(components[members])
        if len(ids) != 1 or np.any((components == ids[0]) & ~members):
            return False
    return True
