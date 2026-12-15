"""Left-to-right segmentation of a word's stroke graph into glyph units (L5, SPEC sections 5 and 7).

A word's pruned L4 graph gives edges; every mask pixel is assigned to its nearest edge, so edges partition the
word's ink. Edges are ranked by the position of their centroid along the word's reading axis (x for paragraph
text; the principal axis of the ink, in either direction, for labels and circular or radial text); a candidate
cut lies between consecutive ranks, and a segment is a run of ranks. Aligning a reader's glyph sequence (STA codes) chooses cuts by dynamic programming
with costs from:

- width: segment width against the label's expected width, where expected widths split the word's width in
  proportion to per-label relative widths (priors from the config, re-estimated from confident alignments);
- cut: ink crossing the cut column, relative to the word's densest column, plus the number of graph
  connections (edges sharing a node) between the two sides, relative to the most connected cut: glyphs are
  joined strokes, so separating edges that meet at a junction costs;
- shape (once prototypes exist): distance between the segment's normalised raster and the label prototype.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

RASTER = 24


@dataclass
class WordGraph:
    word_id: str
    x0: int
    y0: int
    mask: np.ndarray            # (h, w) bool, word's own ink at the alignment threshold
    edge_ids: list[str]         # in rank order (by centroid x)
    edge_cx: np.ndarray         # centroid x per ranked edge (region px)
    rank_map: np.ndarray        # (h, w) int: rank of the nearest edge for mask pixels, -1 elsewhere
    col_ink: np.ndarray         # ink pixels per column
    cut_x: np.ndarray           # cut between rank r-1 and r at cut_x[r] (r = 1..E-1), region px
    cut_cost: np.ndarray        # per cut: column ink at the cut / densest column
    cut_links: np.ndarray       # per cut: node-sharing edge pairs across the cut / most connected cut
    span_x: np.ndarray          # (E, 2) min/max reading coordinate of each ranked edge's pixels
    axis: tuple[float, float]   # unit reading direction (dx, dy) at the word's centre
    proj: object = None         # region (xs, ys) -> reading coordinate
    rasters: dict = field(default_factory=dict)  # (i, j) -> uint8 raster of ranks [i, j)

    reading_frame_model: bool = False   # express prototype and height measurements along the reading axis

    @property
    def n_edges(self) -> int:
        return len(self.edge_ids)


def principal_axis(mask: np.ndarray, min_elongation: float) -> tuple[float, float]:
    """Unit major axis of the ink pixels, oriented with a non-negative x component; (1, 0) when the ink is
    not elongated enough to define a direction."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        return 1.0, 0.0
    c = np.cov(np.c_[xs, ys].T.astype(float))
    vals, vecs = np.linalg.eigh(c)
    if vals[0] <= 0 or vals[1] / max(vals[0], 1e-9) < min_elongation ** 2:
        return 1.0, 0.0
    v = vecs[:, 1]
    if v[0] < 0 or (v[0] == 0 and v[1] < 0):
        v = -v
    return float(v[0]), float(v[1])


def build(word_id: str, x0: int, y0: int, mask: np.ndarray, edges: list[dict],
          axis: tuple[float, float] = (1.0, 0.0), proj_fn=None) -> WordGraph | None:
    """``edges``: L4 rows (pruned graph) with path_x / path_y in S1 px; ``axis``: reading direction (reported,
    and used as a linear reading coordinate unless ``proj_fn`` maps region (xs, ys) to the coordinate, e.g.
    arc length along a ring)."""
    if not edges or not mask.any():
        return None
    h, w = mask.shape
    ax, ay = axis
    if proj_fn is None:
        proj_fn = lambda xx, yy: xx * ax + yy * ay  # noqa: E731
    lab = np.zeros((h, w), np.int32)  # 0 background, k+1 for edge k's skeleton pixels
    cx = []
    nodes = [(e.get("node_a"), e.get("node_b")) for e in edges]
    for k, e in enumerate(edges):
        c = np.clip(np.round(np.array(e["path_x"]) - 0.5 - x0).astype(int), 0, w - 1)
        r = np.clip(np.round(np.array(e["path_y"]) - 0.5 - y0).astype(int), 0, h - 1)
        lab[r, c] = k + 1
        cx.append(float(np.mean(proj_fn(c.astype(float), r.astype(float)))))
    order = np.argsort(cx, kind="stable")
    rank_of = np.empty(len(edges), np.int32)
    rank_of[order] = np.arange(len(edges))
    # nearest skeleton pixel (and its edge) for every pixel
    src = (lab == 0).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    seed_edge = np.zeros(labels.max() + 1, np.int32)
    ys, xs = np.nonzero(lab)
    seed_edge[labels[ys, xs]] = lab[ys, xs] - 1
    nearest = seed_edge[labels]
    rank_map = np.where(mask, rank_of[nearest], -1)
    gy, gx = np.mgrid[0:h, 0:w]
    proj = proj_fn(gx.astype(float), gy.astype(float))   # reading coordinate of every pixel
    pmin = float(np.floor(proj[mask].min()))
    col = np.bincount(np.floor(proj[mask] - pmin).astype(int)).astype(float)  # ink per axis position
    cxs = np.array(cx)[order]
    cut_x = np.r_[0.0, (cxs[1:] + cxs[:-1]) / 2]
    peak = max(col.max(), 1.0)
    cut_cost = np.array([col[int(np.clip(round(x - pmin), 0, len(col) - 1))] / peak for x in cut_x])
    links = np.zeros(len(edges))
    ranked_nodes = [set(n for n in nodes[i] if n is not None) for i in order]
    for j in range(1, len(edges)):
        left = set().union(*ranked_nodes[:j]) if j else set()
        links[j] = sum(1 for nd in ranked_nodes[j:] if nd & left)
    links = links / max(links.max(), 1.0)
    span = np.zeros((len(edges), 2))
    for r in range(len(edges)):
        pp = proj[rank_map == r]
        span[r] = (pp.min(), pp.max() + 1) if len(pp) else (cxs[r], cxs[r] + 1)
    return WordGraph(word_id, x0, y0, mask, [edges[i]["edge_id"] for i in order], cxs, rank_map, col, cut_x,
                     cut_cost, links, span, (ax, ay), proj_fn)


def seg_extent(g: WordGraph, i: int, j: int) -> tuple[float, float]:
    """Extent along the reading axis (region px) of ranks [i, j)."""
    return float(g.span_x[i:j, 0].min()), float(g.span_x[i:j, 1].max())


def seg_mask(g: WordGraph, i: int, j: int) -> np.ndarray:
    return (g.rank_map >= i) & (g.rank_map < j)


def shape_raster(mask: np.ndarray, axis: tuple[float, float] | None = None) -> np.ndarray:
    """Tight square-padded raster. An optional S1 tangent puts reading to the right, with no reflection."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return np.zeros((RASTER, RASTER), np.uint8)
    crop = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8) * 255
    if axis is not None and axis != (1.0, 0.0):
        dx, dy = axis
        # Rotate about the crop origin, then translate the rotated pixel centres into their bounding box.
        rotation = np.array([[dx, dy], [-dy, dx]])
        h, w = crop.shape
        corners = np.array([[0, 0], [w - 1, 0], [0, h - 1], [w - 1, h - 1]]) @ rotation.T
        size = np.ceil(np.ptp(corners, axis=0)).astype(int) + 1
        transform = np.column_stack((rotation, -corners.min(axis=0)))
        rotated = cv2.warpAffine(crop, transform, tuple(size), flags=cv2.INTER_LINEAR)
        x, y, w, h = cv2.boundingRect(rotated)
        if w and h:
            crop = rotated[y:y + h, x:x + w]
    size = max(crop.shape)
    pad = np.zeros((size, size), np.uint8)
    oy, ox = (size - crop.shape[0]) // 2, (size - crop.shape[1]) // 2
    pad[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    return cv2.resize(pad, (RASTER, RASTER), interpolation=cv2.INTER_AREA)


def seg_raster(g: WordGraph, i: int, j: int) -> np.ndarray:
    """Raster for both prototype estimation and alignment scoring."""
    key = (i, j)
    if key in g.rasters:
        return g.rasters[key]
    r = shape_raster(seg_mask(g, i, j), g.axis if g.reading_frame_model else None)
    g.rasters[key] = r
    return r


@dataclass
class Model:
    rel_width: dict[str, float]          # label or family -> relative width
    width_sigma: float                   # relative tolerance of widths
    cut_weight: float
    link_weight: float
    shape_weight: float
    prototypes: dict[str, np.ndarray]    # label -> mean raster (float, 0..1)

    def width_of(self, label: str) -> float:
        return self.rel_width.get(label, self.rel_width.get(label[0], 1.0))


@dataclass
class Alignment:
    cuts: list[int]                      # rank boundaries, len = n_labels + 1, from 0 to E
    costs: list[float]                   # per glyph
    total: float
    alternatives: list[list[float]]      # per internal boundary: alternative cut x (region px)


def align(g: WordGraph, labels: list[str], m: Model, p: dict, *, segment_adjustment=None) -> Alignment | None:
    """Minimum-cost assignment of consecutive edge ranks to ``labels`` (each glyph gets at least one edge)."""
    n, E = len(labels), g.n_edges
    if n == 0 or E < n:
        return None
    left, right = g.span_x[:, 0].min(), g.span_x[:, 1].max()
    wword = max(right - left, 1.0)
    rel = np.array([m.width_of(lb) for lb in labels])
    expect = wword * rel / rel.sum()
    max_span = p["max_span_factor"]

    def seg_cost(k: int, i: int, j: int) -> float:
        a, b = seg_extent(g, i, j)
        wseg = b - a
        e = expect[k]
        if wseg > max_span * e + p["max_span_slack_px"]:
            return np.inf
        c = 0.5 * ((wseg - e) / (m.width_sigma * e)) ** 2
        proto = m.prototypes.get(labels[k])
        if proto is not None and m.shape_weight > 0:
            r = seg_raster(g, i, j).astype(np.float32) / 255.0
            c += m.shape_weight * float(np.mean((r - proto) ** 2)) / max(float(np.mean(proto ** 2)), 1e-6)
        if segment_adjustment is not None:
            c += segment_adjustment(k, i, j)
        return c

    inf = np.inf
    f = np.full((n + 1, E + 1), inf)
    back = np.zeros((n + 1, E + 1), int)
    f[0, 0] = 0.0
    for k in range(n):
        for j in range(k + 1, E - (n - k - 1) + 1):
            cut_pen = m.cut_weight * g.cut_cost[j] + m.link_weight * g.cut_links[j] if j < E else 0.0
            best, arg = inf, -1
            for i in range(k, j):
                if f[k, i] == inf:
                    continue
                v = f[k, i] + seg_cost(k, i, j) + cut_pen
                if v < best:
                    best, arg = v, i
            f[k + 1, j], back[k + 1, j] = best, arg
    if f[n, E] == inf:
        return None
    cuts = [E]
    for k in range(n, 0, -1):
        cuts.append(back[k, cuts[-1]])
    cuts = cuts[::-1]
    costs = []
    for k in range(n):
        c1 = cuts[k + 1]
        pen = m.cut_weight * g.cut_cost[c1] + m.link_weight * g.cut_links[c1] if c1 < E else 0.0
        costs.append(float(seg_cost(k, cuts[k], cuts[k + 1]) + pen))
    # alternatives: moving one internal cut while the others stay, within delta of the optimum
    alts = []
    for b in range(1, n):
        lo, hi = cuts[b - 1] + 1, cuts[b + 1] - 1
        here = []
        for c in range(lo, hi + 1):
            if c == cuts[b]:
                continue
            v = (seg_cost(b - 1, cuts[b - 1], c) + seg_cost(b, c, cuts[b + 1])
                 + m.cut_weight * g.cut_cost[c] + m.link_weight * g.cut_links[c])
            ref = costs[b - 1] + costs[b]
            if segment_adjustment is not None and cuts[b + 1] < E:
                # The next boundary is fixed in both proposals and is absent from v.
                ref -= m.cut_weight * g.cut_cost[cuts[b + 1]] + m.link_weight * g.cut_links[cuts[b + 1]]
            if v - ref <= p["alternative_delta"]:
                here.append(float(g.cut_x[c]))
        alts.append(here)
    return Alignment(cuts, costs, float(f[n, E]), alts)
