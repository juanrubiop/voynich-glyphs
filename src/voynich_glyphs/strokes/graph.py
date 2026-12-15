"""Skeleton graphs of binary ink masks (L4, SPEC sections 5 and 7).

Coordinates are S1 pixel-centre positions (pixel (c, r) of a region at (x0, y0) is at x0 + c + 0.5,
y0 + r + 0.5), in the frame of SPEC section 6.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from skimage.morphology import skeletonize

OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


@dataclass
class Node:
    idx: int
    pixels: list[tuple[int, int]]   # (row, col) skeleton pixels forming the node
    kind: str                       # end, junction, isolated, loop

    @property
    def rc(self) -> tuple[float, float]:
        a = np.array(self.pixels, float)
        return float(a[:, 0].mean()), float(a[:, 1].mean())


@dataclass
class Edge:
    idx: int
    a: int                          # node index at the start of ``path``
    b: int                          # node index at the end
    path: list[tuple[int, int]]     # (row, col) pixels from a to b, including node pixels at both ends


@dataclass
class Graph:
    nodes: list[Node] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)

    def degree(self, n: int) -> int:
        return sum((e.a == n) + (e.b == n) for e in self.edges)


def skeleton(mask: np.ndarray) -> np.ndarray:
    return skeletonize(mask.astype(bool))


def _neighbours(sk: np.ndarray, r: int, c: int):
    h, w = sk.shape
    for dr, dc in OFFSETS:
        rr, cc = r + dr, c + dc
        if 0 <= rr < h and 0 <= cc < w and sk[rr, cc]:
            yield rr, cc


def extract(sk: np.ndarray) -> Graph:
    """Graph of an 8-connected skeleton: nodes are clusters of pixels with degree != 2 (ends, junctions,
    isolated pixels); edges are the degree-2 pixel chains between them. Closed loops without such pixels
    get one 'loop' node."""
    sk = sk.astype(bool)
    h, w = sk.shape
    kern = np.ones((3, 3), np.float32)
    kern[1, 1] = 0
    deg = cv2.filter2D(sk.astype(np.float32), -1, kern, borderType=cv2.BORDER_CONSTANT).astype(int) * sk
    nodepx = sk & (deg != 2)
    n, lab = cv2.connectedComponents(nodepx.astype(np.uint8), connectivity=8)
    g = Graph()
    for k in range(1, n):
        rr, cc = np.nonzero(lab == k)
        pix = list(zip(rr.tolist(), cc.tolist()))
        d = max(deg[r, c] for r, c in pix)
        kind = "isolated" if d == 0 else ("end" if len(pix) == 1 and d == 1 else "junction")
        g.nodes.append(Node(k - 1, pix, kind))
    node_of = lab - 1  # -1 where not a node pixel
    visited = np.zeros_like(sk)

    def trace(start_node: int, first: tuple[int, int], prev: tuple[int, int]):
        path = [prev, first]
        cur, before = first, prev
        while True:
            if node_of[cur] >= 0:
                return node_of[cur], path
            visited[cur] = True
            nxt = [p for p in _neighbours(sk, *cur) if p != before and not (node_of[p] < 0 and visited[p])
                   and p not in path[-3:]]
            if not nxt:
                return None, path
            # prefer a node pixel, then a 4-neighbour (keeps diagonal shortcuts from skipping pixels)
            nxt.sort(key=lambda p: (node_of[p] < 0, abs(p[0] - cur[0]) + abs(p[1] - cur[1])))
            before, cur = cur, nxt[0]
            path.append(cur)

    seen_edges = set()
    for nd in g.nodes:
        for r, c in nd.pixels:
            for p in _neighbours(sk, r, c):
                if node_of[p] == nd.idx or (node_of[p] < 0 and visited[p]):
                    continue
                if node_of[p] >= 0:  # two node clusters touching directly
                    key = tuple(sorted([(nd.idx, (r, c)), (int(node_of[p]), p)]))
                    if node_of[p] != nd.idx and key not in seen_edges:
                        seen_edges.add(key)
                        g.edges.append(Edge(len(g.edges), nd.idx, int(node_of[p]), [(r, c), p]))
                    continue
                end, path = trace(nd.idx, p, (r, c))
                if end is None:
                    end = nd.idx
                g.edges.append(Edge(len(g.edges), nd.idx, int(end), path))
    # loops with no node pixels
    rest = sk & ~visited & (node_of < 0)
    while rest.any():
        r, c = map(int, np.argwhere(rest)[0])
        nid = len(g.nodes)
        g.nodes.append(Node(nid, [(r, c)], "loop"))
        node_of[r, c] = nid
        visited[r, c] = True
        nb = list(_neighbours(sk, r, c))
        if nb:
            _, path = trace(nid, nb[0], (r, c))
            if path[-1] != (r, c):
                path.append((r, c))
            g.edges.append(Edge(len(g.edges), nid, nid, path))
        rest = sk & ~visited & (node_of < 0)
    return g


def stroke_distance(mask: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance from each mask pixel to the nearest background pixel centre (0 outside).
    SciPy's transform is used because OpenCV's exact mode gives slightly different floats depending on its
    thread count, which made rebuilds differ in the last digits."""
    m = np.asarray(mask, bool)
    if not m.any():
        return np.zeros(m.shape, np.float64)
    padded = np.pad(m, 1, constant_values=False)  # the region border counts as background
    return distance_transform_edt(padded)[1:-1, 1:-1]


def merge_degree2(g: Graph) -> Graph:
    """Remove non-end nodes that join exactly two distinct edges (left by pruning), joining the edges."""
    nodes = {n.idx: n for n in g.nodes}
    edges = {e.idx: e for e in g.edges}
    changed = True
    while changed:
        changed = False
        for nid, nd in list(nodes.items()):
            if nd.kind in ("end", "isolated"):
                continue
            inc = [e for e in edges.values() if nid in (e.a, e.b)]
            if len(inc) != 2 or inc[0].idx == inc[1].idx or any(e.a == e.b for e in inc):
                continue
            e1, e2 = inc
            p1 = e1.path if e1.b == nid else e1.path[::-1]
            p2 = e2.path if e2.a == nid else e2.path[::-1]
            a = e1.a if e1.b == nid else e1.b
            b = e2.b if e2.a == nid else e2.a
            path = p1 + [q for q in p2 if q not in set(p1[-3:])]
            del edges[e2.idx]
            edges[e1.idx] = Edge(e1.idx, a, b, path)
            del nodes[nid]
            changed = True
            break
    remap = {old: new for new, old in enumerate(sorted(nodes))}
    out = Graph()
    for old in sorted(nodes):
        n = nodes[old]
        out.nodes.append(Node(remap[old], n.pixels, n.kind))
    for new, old in enumerate(sorted(edges)):
        e = edges[old]
        out.edges.append(Edge(new, remap[e.a], remap[e.b], e.path))
    return out


def prune(sk: np.ndarray, g: Graph, spur_px: float, min_isolated_px: float) -> np.ndarray:
    """Skeleton with spurs (end-to-junction edges shorter than ``spur_px``) and isolated pieces (components
    whose total edge length is below ``min_isolated_px``) removed; node pixels of junctions are kept."""
    out = sk.copy().astype(bool)
    deg = {n.idx: g.degree(n.idx) for n in g.nodes}
    for e in g.edges:
        ka, kb = g.nodes[e.a].kind, g.nodes[e.b].kind
        length = _pathlen(e.path)
        if length < spur_px and {ka, kb} == {"end", "junction"} and deg[e.a if ka == "junction" else e.b] >= 3:
            end_node = e.a if ka == "end" else e.b
            for p in e.path:
                if p not in g.nodes[e.a if ka == "junction" else e.b].pixels:
                    out[p] = False
            for p in g.nodes[end_node].pixels:
                out[p] = False
    n, lab = cv2.connectedComponents(out.astype(np.uint8), connectivity=8)
    for k in range(1, n):
        comp = lab == k
        if comp.sum() < min_isolated_px:
            out[comp] = False
    return out


def _pathlen(path) -> float:
    a = np.array(path, float)
    return float(np.hypot(*np.diff(a, axis=0).T).sum()) if len(a) > 1 else 0.0


@dataclass
class EdgeGeom:
    center: np.ndarray       # (n, 2) smoothed centreline x, y (S1 px)
    path_xy: np.ndarray      # (n, 2) pixel centres x, y
    width: np.ndarray        # local stroke width, px: 2 d - 1, d = exact distance to the nearest background pixel
    intensity: np.ndarray    # continuous ink map along the path
    length: float
    mean_curv: float         # mean |curvature|, rad / px
    max_curv: float
    direction: float         # mean axial direction, rad in [0, pi)
    direction_var: float     # circular variance of axial direction (0 straight, 1 isotropic)
    tangent_a: np.ndarray    # unit vector leaving node a along the edge
    tangent_b: np.ndarray    # unit vector leaving node b along the edge


def geometry(e: Edge, x0: int, y0: int, dist: np.ndarray, prob: np.ndarray, smooth_px: float,
             tangent_px: int) -> EdgeGeom:
    rc = np.array(e.path, float)
    xy = np.c_[rc[:, 1] + x0 + 0.5, rc[:, 0] + y0 + 0.5]
    if len(xy) >= 3 and smooth_px > 0:
        c = np.c_[gaussian_filter1d(xy[:, 0], smooth_px, mode="nearest"),
                  gaussian_filter1d(xy[:, 1], smooth_px, mode="nearest")]
        c[0], c[-1] = xy[0], xy[-1]
    else:
        c = xy.copy()
    rr, cc = rc[:, 0].astype(int), rc[:, 1].astype(int)
    width = 2.0 * dist[rr, cc] - 1.0
    inten = prob[rr, cc]
    seg = np.diff(c, axis=0)
    sl = np.hypot(seg[:, 0], seg[:, 1])
    length = float(sl.sum())
    if len(seg) >= 2:
        ang = np.arctan2(seg[:, 1], seg[:, 0])
        turn = np.angle(np.exp(1j * np.diff(ang)))
        ds = np.maximum((sl[1:] + sl[:-1]) / 2, 1e-9)
        k = np.abs(turn) / ds
        mean_curv, max_curv = float(np.average(k, weights=ds)), float(k.max())
    else:
        mean_curv = max_curv = 0.0
    if len(seg) >= 1 and length > 0:
        z = np.sum(sl * np.exp(2j * np.arctan2(seg[:, 1], seg[:, 0]))) / length
        direction = float((np.angle(z) / 2) % np.pi)
        dvar = float(1 - np.abs(z))
    else:
        direction, dvar = 0.0, 0.0

    def tangent(points):
        k = min(tangent_px, len(points) - 1)
        if k < 1:
            return np.zeros(2)
        v = points[k] - points[0]
        nrm = np.hypot(*v)
        return v / nrm if nrm > 0 else np.zeros(2)

    return EdgeGeom(c, xy, width, inten, length, mean_curv, max_curv, direction, dvar, tangent(c), tangent(c[::-1]))


@dataclass
class Stroke:
    edges: list[int]
    links: list[float]       # continuity of each junction passage along the chain
    kind: str                # primary or alternative

    @property
    def score(self) -> float:
        return float(np.mean(self.links)) if self.links else 1.0


def strokes(g: Graph, geo: dict[int, EdgeGeom], min_continuity: float) -> list[Stroke]:
    """Stroke hypotheses through junctions by continuity of direction.

    At each junction, every pair of edge ends gets a continuity score u . v, where u is the direction of
    arrival along one edge and v the direction of departure along the other (1: straight through). Pairs are
    matched greedily by score (each end used once) into primary links; chains of primary links form primary
    strokes, so every edge is in exactly one primary stroke. Remaining pairs scoring at least
    ``min_continuity`` form two-edge alternative strokes, so an edge may belong to several hypotheses."""
    ends: dict[int, list[tuple[int, str]]] = {}
    for e in g.edges:
        if e.a == e.b:
            continue
        for node, side in ((e.a, "a"), (e.b, "b")):
            if g.nodes[node].kind == "junction":
                ends.setdefault(node, []).append((e.idx, side))
    link: dict[tuple[int, str], tuple[tuple[int, str], float]] = {}
    alternatives = []
    for node, lst in ends.items():
        pairs = []
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                (ei, si), (ej, sj) = lst[i], lst[j]
                if ei == ej:
                    continue
                ti = geo[ei].tangent_a if si == "a" else geo[ei].tangent_b
                tj = geo[ej].tangent_a if sj == "a" else geo[ej].tangent_b
                pairs.append((float(np.dot(-ti, tj)), lst[i], lst[j]))
        pairs.sort(key=lambda t: -t[0])
        used = set()
        for score, p, q in pairs:
            if score < min_continuity:
                continue
            if p in used or q in used:
                alternatives.append(Stroke([p[0], q[0]], [score], "alternative"))
                continue
            used |= {p, q}
            link[p] = (q, score)
            link[q] = (p, score)
    out, done = [], set()
    for e in g.edges:
        if e.idx in done:
            continue
        # walk to one end of the chain, then collect forwards
        cur, side = e.idx, "a"
        guard = 0
        while (cur, side) in link and guard <= len(g.edges):
            (nxt, nside), _ = link[(cur, side)]
            cur, side = nxt, ("b" if nside == "a" else "a")
            guard += 1
            if cur == e.idx:
                break
        chain, scores = [cur], []
        done.add(cur)
        out_side = "b" if side == "a" else "a"
        while (cur, out_side) in link:
            (nxt, nside), sc = link[(cur, out_side)]
            if nxt in done:
                scores.append(sc)
                break
            chain.append(nxt)
            scores.append(sc)
            done.add(nxt)
            cur, out_side = nxt, ("b" if nside == "a" else "a")
        out.append(Stroke(chain, scores, "primary"))
    return out + alternatives


def persistence(paths: list[np.ndarray], sweep_skeletons: list[np.ndarray], tol_px: float,
                min_fraction: float) -> list[list[bool]]:
    """For each path ((n, 2) row, col pixels) and each sweep skeleton: does at least ``min_fraction`` of the
    path lie within ``tol_px`` of that skeleton?"""
    dts = [cv2.distanceTransform((~s).astype(np.uint8), cv2.DIST_L2, 3) if s.any() else None
           for s in sweep_skeletons]
    out = []
    for p in paths:
        rr, cc = p[:, 0], p[:, 1]
        row = []
        for dt in dts:
            row.append(bool(dt is not None and (dt[rr, cc] <= tol_px).mean() >= min_fraction))
        out.append(row)
    return out
