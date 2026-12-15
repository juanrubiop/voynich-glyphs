"""Reopen a collapsed L2 snap inside its placed rectangle, using the existing S1 ink map."""

import hashlib
from functools import lru_cache

import cv2
import numpy as np
import pyarrow.parquet as pq

from voynich_glyphs.ink.run import load_map
from voynich_glyphs.strokes.graph import extract, merge_degree2, prune, skeleton
from voynich_glyphs.strokes.run import page_bands
from voynich_glyphs.wordink import Band


@lru_cache(maxsize=1)
def _page_map(ink_dir, folio):
    row, = pq.read_table(ink_dir / "maps.parquet", columns=["path"],
                         filters=[("folio", "=", folio), ("source", "=", "S1")]).to_pylist()
    return load_map(ink_dir / row["path"])


def registered_region(word, neighbors, band, prob, threshold, p):
    """Keep local ink supported by the original rectangle and its paragraph band."""
    x, y, w, h = (word[f"box_{k}"] for k in ("x", "y", "w", "h"))
    pad = p["context_pad_px"]
    x0, y0 = max(0, int(np.floor(x)) - pad), max(0, int(np.floor(y)) - pad)
    x1, y1 = min(prob.shape[1], int(np.ceil(x + w)) + pad), min(prob.shape[0], int(np.ceil(y + h)) + pad)
    if x1 <= x0 or y1 <= y0:
        return None
    yy, xx = np.ogrid[y0:y1, x0:x1]
    xx, yy = xx + 0.5, yy + 0.5
    inside = (xx >= x) & (xx < x + w) & (yy >= y) & (yy < y + h)
    margin = min(pad, h * p["margin_height_fraction"])
    baseline = band.a + band.b * xx
    # Cut a stroke that crosses a line boundary at the measured band. Assigning the
    # entire connected component can put two touching words on the same line.
    allowed = ((xx >= x - margin) & (xx < x + w + margin) &
               (yy >= y - margin) & (yy < y + h + margin) &
               (abs(yy - baseline) <= band.half * p["band_width_factor"]))
    for nb in neighbors:
        if nb["word_id"] == word["word_id"]:
            continue
        nx, ny, nw, nh = (nb[f"box_{k}"] for k in ("x", "y", "w", "h"))
        if nx >= x1 or nx + nw <= x0 or ny >= y1 or ny + nh <= y0:
            continue
        competing = (xx >= nx) & (xx < nx + nw) & (yy >= ny) & (yy < ny + nh)
        # Within the target rectangle, prefer its fitted line. In the margin, a
        # different registered box owns its own pixels first.
        if nb["line_id"] == word["line_id"]:
            nearer = abs(xx - (nx + nw / 2)) < abs(xx - (x + w / 2))
        else:
            nearer = abs(yy - (ny + nh / 2)) < abs(yy - baseline)
        allowed &= ~(competing & (~inside | nearer))

    binary = (prob[y0:y1, x0:x1] >= threshold) & allowed
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    inside_px = np.bincount(labels[inside], minlength=n)
    area = stats[:, cv2.CC_STAT_AREA]
    keep = (area >= p["min_component_px"]) & (inside_px >= p["min_inside_fraction"] * area)
    # Reject narrow strokes running across the full text band (frame lines and plant stems).
    heights, widths = stats[:, cv2.CC_STAT_HEIGHT], stats[:, cv2.CC_STAT_WIDTH]
    ruled = (heights >= p["rule_band_fraction"] * 2 * band.half) & (heights >= p["rule_aspect"] * widths)
    keep &= ~ruled
    keep[0] = False
    mask = keep[labels]
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    # Require ink on the expected text line and a meaningful increase over the failed snap.
    offset = np.median(ys + y0 - (band.a + band.b * (xs + x0)))
    if abs(offset) > p["max_core_offset"] * band.core or np.ptp(xs) + 1 < p["min_width_gain"] * word["w"]:
        return None
    return x0, y0, mask


def _edges(cfg, word, region, threshold, *, variant="registered_box"):
    x, y, mask = region
    p = cfg["strokes"]["prune"]
    sk = skeleton(mask)
    raw = merge_degree2(extract(sk))
    graph = merge_degree2(extract(prune(sk, raw, p["spur_px"], p["min_isolated_px"])))
    wid = word["word_id"]
    chash = cfg.hash
    prefix = f"{wid}|{variant}|{threshold}|{x}|{y}"
    node_ids = [hashlib.sha256(f"{prefix}|node|{n.rc}".encode()).hexdigest()[:16] for n in graph.nodes]
    rows = []
    for edge in graph.edges:
        coords = np.array(edge.path, dtype="<i4")
        eid = hashlib.sha256(prefix.encode() + coords.tobytes()).hexdigest()[:16]
        rows.append({"word_id": wid, "folio": word["folio"], "source": "S1", "threshold": threshold,
                     "pruned": True, "edge_id": eid, "node_a": node_ids[edge.a], "node_b": node_ids[edge.b],
                     "path_x": (coords[:, 1] + x + 0.5).tolist(), "path_y": (coords[:, 0] + y + 0.5).tolist(),
                     "layer_version": cfg.layer_version("l4"), "config_hash": chash})
    return rows


def box_graphs(cfg, source_cfg, folio, words, word_ids, threshold, band_masks):
    """Return registered-box graph candidates only on measured, near-horizontal paragraph lines."""
    p = cfg["faint"]["registered_box"]
    bands = page_bands(source_cfg, folio, words, band_masks)
    # A collapsed word can miss the line-fit guard. Its siblings share the same fitted line.
    line_bands = {w["line_id"]: bands[w["word_id"]] for w in words if isinstance(bands.get(w["word_id"]), Band)}
    out = {}
    for w in words:
        if w["word_id"] not in word_ids or w["w"] > p["max_snap_width_ratio"] * w["box_w"]:
            continue
        band = line_bands.get(w["line_id"])
        if band is None or abs(np.degrees(np.arctan(band.b))) > p["max_line_angle_deg"]:
            continue
        x, y = w["box_x"] + w["box_w"] / 2, w["box_y"] + w["box_h"] / 2
        if abs(y - (band.a + band.b * x)) > p["max_box_center_offset"] * w["box_h"]:
            continue
        region = registered_region(w, words, band, _page_map(source_cfg.path_of("ink"), folio), threshold, p)
        if region is not None:
            rows = _edges(cfg, w, region, threshold)
            if rows:
                out[w["word_id"]] = (*region, rows)
    return out
