"""Unit tests for L3/L4 building blocks on synthetic data."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from voynich_glyphs import rle
from voynich_glyphs.ink.model import fit, page_mask
from voynich_glyphs.strokes.graph import (
    extract, geometry, merge_degree2, persistence, prune, skeleton, stroke_distance, strokes,
)

RNG = np.random.default_rng(20261209)


# -- RLE -------------------------------------------------------------------
@pytest.mark.parametrize("shape", [(1, 1), (5, 7), (40, 13)])
def test_rle_round_trip(shape):
    m = RNG.random(shape) > 0.6
    c = rle.encode(m)
    assert np.array_equal(rle.decode(c, shape), m) and rle.area(c) == int(m.sum())


def test_rle_is_column_major_starting_with_zeros():
    m = np.array([[1, 0], [1, 1]], bool)  # column-major: 1,1,0,1
    assert rle.encode(m) == [0, 2, 1, 1]
    with pytest.raises(ValueError):
        rle.decode([1, 2], (2, 2))


# -- ink model -------------------------------------------------------------------
def test_ink_score_density_and_colour_gate():
    # feature 0: darkness; feature 1: a colour channel. Ink is dark with colour 0.4; paint ('other') is
    # mid-dark with colour 1.0; parchment is light with colour 0.8.
    feats = np.zeros((60, 60, 2), np.float32)
    feats[..., 0] = RNG.normal(0.02, 0.005, (60, 60))
    feats[..., 1] = RNG.normal(0.8, 0.02, (60, 60))
    feats[20:40, 20:40, 0] = RNG.normal(0.4, 0.01, (20, 20))
    feats[20:40, 20:40, 1] = RNG.normal(0.4, 0.02, (20, 20))
    feats[45:, 30:, 0] = 0.3
    feats[45:, 30:, 1] = RNG.normal(1.0, 0.02, (15, 30))  # 10 sigma off the parchment-ink segment
    ink = np.zeros((60, 60), bool)
    ink[22:38, 22:38] = True
    parch = np.zeros((60, 60), bool)
    parch[:15] = True
    other = np.zeros((60, 60), bool)
    other[45:] = True
    p = {"samples_per_class": 1000, "min_samples": 50, "cov_reg": 1e-5, "gate_k": 3.0}
    m = fit(feats, {"ink": ink, "parchment": parch, "other": other}, p, 1, [1])
    sc = m.score(feats)
    assert sc[25:35, 25:35].mean() > 0.9 and sc[:15].mean() < 0.05
    assert sc[50:, 40:].mean() < 0.1          # dark paint suppressed by the colour gate
    half = feats.copy()
    half[25:35, 25:35, 0] = 0.21              # half-dark ink (a mixture with parchment) gets an intermediate
    half[25:35, 25:35, 1] = 0.6               # score: its colour lies on the parchment-ink segment
    assert 0.3 < m.score(half)[25:35, 25:35].mean() < 0.7
    nogate = fit(feats, {"ink": ink, "parchment": parch, "other": other}, p, 1, [])
    assert nogate.score(feats)[50:, 40:].mean() > 0.6  # single band: density only


def test_page_mask_fills_holes_and_drops_background():
    lum = np.full((100, 100), 0.05, np.float32)
    lum[10:90, 15:85] = 0.8
    lum[40:50, 40:50] = 0.1  # dark ink inside the page
    m = page_mask(lum, {"min_lightness": 0.25, "open_px": 3})
    assert m[45, 45] and m[50, 20] and not m[5, 5]


# -- graphs -------------------------------------------------------------------
def _draw(kind):
    m = np.zeros((80, 80), np.uint8)
    if kind == "T":
        cv2.line(m, (10, 20), (70, 20), 1, 5)
        cv2.line(m, (40, 20), (40, 70), 1, 5)
    elif kind == "X":
        cv2.line(m, (10, 10), (70, 70), 1, 5)
        cv2.line(m, (10, 70), (70, 10), 1, 5)
    elif kind == "O":
        cv2.circle(m, (40, 40), 25, 1, 5)
    elif kind == "spur":
        cv2.line(m, (10, 40), (70, 40), 1, 5)
        cv2.line(m, (40, 40), (43, 34), 1, 3)
    return m.astype(bool)


@pytest.mark.parametrize("kind,n_edges,kinds", [
    ("T", 3, ["end", "end", "end", "junction"]),
    ("X", 4, ["end", "end", "end", "end", "junction"]),
    ("O", 1, ["loop"]),
])
def test_extract_topology_and_coverage(kind, n_edges, kinds):
    sk = skeleton(_draw(kind))
    g = merge_degree2(extract(sk))
    assert sorted(n.kind for n in g.nodes) == kinds and len(g.edges) == n_edges
    covered = {p for e in g.edges for p in e.path} | {p for n in g.nodes for p in n.pixels}
    assert covered == set(map(tuple, np.argwhere(sk)))


def test_prune_removes_spur_and_merges():
    m = _draw("spur")
    sk = skeleton(m)
    g = extract(sk)
    g2 = merge_degree2(extract(prune(sk, g, 10, 5)))
    assert sorted(n.kind for n in g2.nodes) == ["end", "end"] and len(g2.edges) == 1


def test_geometry_width_length_and_strokes():
    m = np.zeros((40, 100), np.uint8)
    m[18:23, 10:90] = 1  # 5 px thick, 80 px long
    sk = skeleton(m.astype(bool))
    g = merge_degree2(extract(sk))
    (e,) = g.edges
    geo = geometry(e, 100, 200, stroke_distance(m), m.astype(np.float32), 2.0, 6)
    assert abs(np.median(geo.width) - 5) <= 1 and 70 <= geo.length <= 82
    assert abs(geo.direction % np.pi) < 0.05 or abs(geo.direction - np.pi) < 0.05
    assert geo.center[:, 0].min() >= 100 and geo.center[:, 1].min() >= 200  # S1 offsets applied
    # T: the bar continues straight through the junction; the stem is its own stroke
    gt = merge_degree2(extract(skeleton(_draw("T"))))
    geos = {x.idx: geometry(x, 0, 0, stroke_distance(_draw("T")), _draw("T").astype(np.float32), 2.0, 6)
            for x in gt.edges}
    prim = [s for s in strokes(gt, geos, 0.7) if s.kind == "primary"]
    assert sorted(len(s.edges) for s in prim) == [1, 2]


def test_persistence_flags_survival():
    sk_full = np.zeros((30, 30), bool)
    sk_full[15, 5:25] = True
    path = np.argwhere(sk_full)
    surv = persistence([path], [sk_full, np.zeros_like(sk_full), np.roll(sk_full, 1, axis=0)], 2.0, 0.8)
    assert surv == [[True, False, True]]
