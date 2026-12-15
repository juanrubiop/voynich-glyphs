"""Refine L10 free-writing partitions in sections with horizontal paragraph writing."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import ndimage
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.schema import write_parquet


def page_widths(cfg: Config, policy: dict, *, words_path: Path | None = None) -> dict[str, float]:
    """Estimate a glyph advance from the registered widths of unambiguous RF paragraph words."""
    table = pq.read_table(words_path or cfg.path_of("words") / "words.parquet",
                          columns=["folio", "illustration", "locus_type", "w", "rf_alignment", "rf_native"])
    code = re.compile(cfg["transcription_tables"]["sta_glyph_regex"])
    widths = defaultdict(list)
    for row in table.to_pylist():
        if (row["illustration"] not in policy["sections"] or not (row["locus_type"] or "").startswith("P")
                or row["rf_alignment"] != "1:1" or not row["rf_native"]):
            continue
        native = "".join(row["rf_native"])
        labels = code.findall(native)
        if labels and "".join(labels) == native and row["w"] > 0:
            widths[row["folio"]].append(row["w"] / len(labels))
    return {f: float(np.median(w)) for f, w in widths.items()}


def cut_columns(mask: np.ndarray, advance: float, policy: dict) -> list[int]:
    """Choose horizontal-projection necks between glyph-size pieces, protecting enclosed counters."""
    if mask.shape[1] < advance * policy["min_span"]:
        return []
    solid = ndimage.binary_fill_holes(mask)
    profile = ndimage.gaussian_filter1d(solid.sum(0).astype(float), policy["smooth_px"])
    valleys, _ = find_peaks(-profile)
    # A long gallows can peak far above its neighbours. Compare both nearby peaks at a typical glyph width.
    window = int(np.ceil(advance))
    candidates = []
    for c in valleys:
        if np.any(solid[:, c] & ~mask[:, c]):
            continue
        peak = min(max(profile[max(0, c-window):c]), max(profile[c+1:c+window+1]))
        depth = profile[c] / peak if peak else 1.0
        if depth > policy["valley_ratio"]:
            continue
        # A high crossbar can connect the stems of a single bench or gallows.
        # Require ink above the join on both sides before separating the stems.
        neck_y = np.nonzero(mask[:, c])[0]
        if not len(neck_y):
            continue
        sides = (mask[:, max(0, c-window):c], mask[:, c+1:c+window+1])
        if all(np.mean(np.nonzero(side)[0] < np.mean(neck_y)) >= policy["min_ink_above"] for side in sides):
            candidates.append((depth, int(c)))
    cuts = [0, mask.shape[1]]
    for _, c in sorted(candidates):
        j = int(np.searchsorted(cuts, c))
        a, b = cuts[j-1:j+1]
        if b - a < advance * policy["min_span"] or min(c-a, b-c) < advance * policy["min_piece_span"]:
            continue
        if min(mask[:, a:c].sum(), mask[:, c:b].sum()) < advance**2 * policy["min_piece_area"]:
            continue
        cuts.insert(j, c)
    return cuts[1:-1]


def geometry(row):
    return row["region_x0"], row["region_y0"], row["region_w"], row["region_h"], tuple(row["rle"])


def _row(template, mask, x0, y0):
    ys, xs = np.nonzero(mask)
    x, y = xs.min(), ys.min()
    tight = mask[y:ys.max()+1, x:xs.max()+1]
    h, w = tight.shape
    x, y = int(x0+x), int(y0+y)
    counts = rle.encode(tight)
    identity = (template["folio"], template["cand_id"], template["method"], template["layer_version"], x, y, w, h, counts)
    return {**template, "unit_id": hashlib.sha256(repr(identity).encode()).hexdigest()[:16],
            "x_min": float(x), "y_min": float(y), "x_max": float(x+w), "y_max": float(y+h),
            "region_x0": x, "region_y0": y, "region_w": w, "region_h": h, "area": int(tight.sum()),
            "axis_dx": 1.0, "axis_dy": 0.0, "rle": counts}


def _mask(r):
    return rle.decode(r["rle"], (r["region_h"], r["region_w"]))


def _join_fragments(rows, advance, p):
    """Attach small, inline fragments to a unique larger body in the same L9 candidate."""
    if len(rows) < 2:
        return rows
    limit = p["fragment_area"] * advance**2
    hosts = [j for j, r in enumerate(rows) if r["area"] >= p["host_area"] * advance**2]
    assigned = defaultdict(list)
    trees = {}
    for i, r in enumerate(rows):
        if r["area"] > limit or r["region_w"] > p["fragment_span"] * advance or i in hosts:
            continue
        mask = _mask(r)
        if np.any(ndimage.binary_fill_holes(mask) & ~mask):
            continue
        yy, xx = np.nonzero(mask)
        points = np.column_stack((xx + r["region_x0"], yy + r["region_y0"]))
        distances = []
        for j in hosts:
            h = rows[j]
            overlap = min(r["x_max"], h["x_max"]) - max(r["x_min"], h["x_min"])
            if overlap < p["min_inline_overlap"] * r["region_w"]:
                continue
            if max(h["y_min"] - r["y_max"], r["y_min"] - h["y_max"]) > advance * p["max_gap"]:
                continue
            if j not in trees:
                y, x = np.nonzero(_mask(h))
                trees[j] = cKDTree(np.column_stack((x+h["region_x0"], y+h["region_y0"])))
            distance = trees[j].query(points)[0].min()
            if distance <= advance * p["max_gap"]:
                distances.append((distance, j))
        distances.sort()
        if distances and (len(distances) == 1 or distances[1][0] - distances[0][0] >= advance * p["min_lead"]):
            assigned[distances[0][1]].append(i)
    removed = {i for parts in assigned.values() for i in parts}
    for j, parts in assigned.items():
        group = [rows[k] for k in [j, *parts]]
        x0, y0 = min(r["region_x0"] for r in group), min(r["region_y0"] for r in group)
        x1 = max(r["region_x0"]+r["region_w"] for r in group)
        y1 = max(r["region_y0"]+r["region_h"] for r in group)
        joined = np.zeros((y1-y0, x1-x0), bool)
        for r in group:
            y, x = r["region_y0"]-y0, r["region_x0"]-x0
            joined[y:y+r["region_h"], x:x+r["region_w"]] |= _mask(r)
        rows[j] = _row(rows[j], joined, x0, y0)
    return [r for i, r in enumerate(rows) if i not in removed]


def refine_candidate(rows, advance, policy):
    """Refine the legacy partition; untouched masks retain their original identities."""
    changed = []
    for r in rows:
        mask = _mask(r)
        cuts = cut_columns(mask, advance, policy)
        if cuts:
            bounds = [0, *cuts, mask.shape[1]]
            changed.extend(_row(r, mask[:, a:b], r["region_x0"]+a, r["region_y0"])
                           for a, b in zip(bounds, bounds[1:]))
        else:
            changed.append(r)
    changed = _join_fragments(changed, advance, policy)
    originals = {geometry(r): r for r in rows}
    return [{**originals.get(geometry(r), r), "position": i} for i, r in enumerate(changed)]


def refine_rows(rows: list[dict], cfg: Config, *, source_cfg: Config | None = None) -> list[dict]:
    policy = cfg["recover"]["free_segmentation"]
    widths = page_widths(source_cfg or cfg, policy)
    groups = defaultdict(list)
    for r in rows:
        groups[r["folio"], r["cand_id"], r["method"]].append(r)
    out = []
    for (folio, _, method), group in groups.items():
        if method == "cc_projection" and folio in widths:
            group = refine_candidate(group, widths[folio], policy)
        out.extend(group)
    return out


def rebuild_free_table(cfg: Config, source_path: Path, destination_path: Path, *, source_cfg: Config | None = None) -> None:
    """Apply the same secondary partition as a fresh L10 run to saved v3 masks."""
    table = pq.read_table(source_path)
    rows = refine_rows(table.to_pylist(), cfg, source_cfg=source_cfg)
    config_hash = cfg.hash
    for r in rows:
        r["config_hash"] = config_hash
    write_parquet(rows, table.schema, destination_path)
