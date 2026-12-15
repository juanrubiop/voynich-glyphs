"""Unit tests for L5 segmentation/alignment and L6 agreement on synthetic words."""

from __future__ import annotations

import cv2
import numpy as np

from voynich_glyphs.glyphs import baseline
from voynich_glyphs.glyphs.agreement import compare, span_iou
from voynich_glyphs.glyphs.segment import Model, align, build, principal_axis, seg_extent
from voynich_glyphs.strokes.graph import extract, merge_degree2, skeleton


def _word(blobs, h=60, w=200):
    """Synthetic word: (x, width) blobs drawn as separate strokes; returns mask and L4-like edges."""
    m = np.zeros((h, w), np.uint8)
    for x, bw in blobs:
        cv2.ellipse(m, (x + bw // 2, 30), (bw // 2, 12), 0, 0, 360, 1, 3)
    mask = m.astype(bool)
    g = merge_degree2(extract(skeleton(mask)))
    edges = []
    for e in g.edges:
        rc = np.array(e.path, float)
        edges.append({"edge_id": f"e{e.idx}", "path_x": (rc[:, 1] + 0.5).tolist(),
                      "path_y": (rc[:, 0] + 0.5).tolist(), "node_a": f"n{e.a}", "node_b": f"n{e.b}"})
    return mask, edges


MODEL = Model({"A": 1.0, "E": 0.5}, 0.5, 2.0, 2.0, 0.0, {})
P = {"max_span_factor": 3.0, "max_span_slack_px": 20, "alternative_delta": 1.0}


def test_align_assigns_one_blob_per_glyph():
    mask, edges = _word([(10, 30), (60, 30), (110, 30)])
    g = build("w", 0, 0, mask, edges)
    a = align(g, ["A1", "A1", "A1"], MODEL, P)
    spans = [seg_extent(g, a.cuts[k], a.cuts[k + 1]) for k in range(3)]
    assert [round(s[0] / 10) for s in spans] == [1, 6, 11]


def test_align_uses_width_priors():
    # wide, narrow, wide blobs read as wide, narrow, wide labels: each label lands on its blob
    mask, edges = _word([(10, 40), (70, 14), (100, 40)])
    g = build("w", 0, 0, mask, edges)
    a = align(g, ["A1", "E1", "A1"], MODEL, P)
    widths = [np.diff(seg_extent(g, a.cuts[k], a.cuts[k + 1]))[0] for k in range(3)]
    assert widths[1] < 0.5 * min(widths[0], widths[2])


def test_too_few_edges_returns_none():
    mask, edges = _word([(10, 30)])
    g = build("w", 0, 0, mask, edges)
    assert align(g, ["A1"] * (g.n_edges + 1), MODEL, P) is None


def test_principal_axis_and_reversed_reading_direction():
    m = np.zeros((100, 100), bool)
    cv2.line(m.view(np.uint8), (10, 10), (90, 90), 1, 5)
    ax = principal_axis(m, 1.3)
    assert abs(ax[0] - ax[1]) < 0.05 and ax[0] > 0
    mask, edges = _word([(10, 30), (60, 30), (110, 30)])
    fwd = build("w", 0, 0, mask, edges, (1.0, 0.0))
    rev = build("w", 0, 0, mask, edges, (-1.0, 0.0))
    assert np.allclose(np.sort(fwd.edge_cx), np.sort(-rev.edge_cx))
    a_f = align(fwd, ["A1", "A1", "A1"], MODEL, P)
    a_r = align(rev, ["A1", "A1", "A1"], MODEL, P)
    first_f = set(fwd.edge_ids[a_f.cuts[0]:a_f.cuts[1]])
    last_r = set(rev.edge_ids[a_r.cuts[2]:a_r.cuts[3]])
    assert first_f == last_r  # the leftmost glyph read forwards is the last one read backwards


def test_baseline_components_and_projection_split():
    m = np.zeros((40, 120), bool)
    m[10:30, 5:25] = True
    m[10:30, 40:100] = True
    m[10:30, 69:71] = True
    m[18:22, 60:80] = False  # thin bridge region still connected
    comps = baseline.components(m, 5)
    assert len(comps) == 2
    two = np.zeros((40, 120), bool)
    two[5:35, 10:40] = True
    two[18:22, 40:60] = True   # thin bridge
    two[5:35, 60:90] = True
    pieces = baseline.projection_split(two, {"smooth_px": 1.0, "valley_ratio": 0.35, "min_width_px": 8})
    assert len(pieces) == 2


def _unit(method, pos, a0, a1, label):
    return {"word_id": "w", "folio": "f", "method": method, "position": pos, "label": label,
            "family": label[0] if label else None, "member": label[1:] if label else None,
            "axis_dx": 1.0, "axis_dy": 0.0, "axis_min": a0, "axis_max": a1, "x_min": a0, "x_max": a1}


def test_agreement_geometry_family_member():
    units = [_unit("ZL", 0, 0, 10, "A1"), _unit("ZL", 1, 10, 20, "K1"),
             _unit("RF", 0, 0, 11, "A1"), _unit("RF", 1, 11, 20, "K2"),
             _unit("GC", 0, 0, 20, "Q1")]
    pos, words = compare(units, ["ZL", "RF", "GC"], None, 0.5, "v", "h")
    zr = [p for p in pos if p["method_a"] == "ZL" and p["method_b"] == "RF"]
    assert [(p["geometry_agree"], p["same_family"], p["same_member"]) for p in zr] == [
        (True, True, True), (True, True, False)]
    allrow = next(r for r in words if r["method_b"] == "all")
    assert allrow["n_same_family"] == 0  # GC's single wide unit disagrees with both positions
    assert span_iou(_unit("A", 0, 0, 10, "A1"), _unit("B", 0, 5, 15, "A1")) == 5 / 15


def test_fit_circle_and_circular_reading_direction():
    from voynich_glyphs.glyphs.axis import candidates, fit_circle
    ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    pts = np.c_[500 + 200 * np.cos(ang), 400 + 200 * np.sin(ang)]
    cx, cy, r = fit_circle(pts)
    assert abs(cx - 500) < 1e-6 and abs(cy - 400) < 1e-6 and abs(r - 200) < 1e-6
    # a word at the top of the ring (angle -90 deg in image coordinates): clockwise reading goes +x
    word = {"locus_type": "Cc", "folio": "f", "line_id": "f.1", "x": 480, "y": 190, "w": 40, "h": 20}
    mask = np.ones((20, 40), bool)
    (rd,) = candidates(word, mask, 480, 190, {("f", "f.1"): (cx, cy, r)}, {"f": (cx, cy)},
                       {"min_elongation": 1.3, "max_paragraph_angle_deg": 25})
    assert rd.mode == "circle_cw" and rd.tangent[0] > 0.99
    xs = np.array([0.0, 39.0])
    assert rd.proj(xs, np.array([10.0, 10.0]))[1] > rd.proj(xs, np.array([10.0, 10.0]))[0]
    # at the bottom of the ring the same clockwise reading goes -x (upside-down text, right to left)
    word2 = dict(word, y=590)
    (rd2,) = candidates(word2, mask, 480, 590, {("f", "f.1"): (cx, cy, r)}, {"f": (cx, cy)},
                        {"min_elongation": 1.3, "max_paragraph_angle_deg": 25})
    assert rd2.tangent[0] < -0.99


def test_paragraph_reading_follows_line_slope_not_ink_axis():
    from voynich_glyphs.glyphs.axis import candidates
    word = {"locus_type": "P0", "folio": "f", "line_id": "f.3", "x": 0, "y": 0, "w": 10, "h": 40}
    tall = np.zeros((40, 10), bool)
    tall[:, 4:6] = True  # a vertically elongated word (tall gallows)
    (rd,) = candidates(word, tall, 0, 0, {}, {}, {"min_elongation": 1.3, "max_paragraph_angle_deg": 25}, 0.02)
    assert rd.mode == "line" and rd.tangent[0] > 0.99


def test_line_band_drops_other_lines_and_guards_outliers():
    from voynich_glyphs.wordink import line_bands
    words, masks = [], {}
    for i in range(5):
        m = np.zeros((60, 40), bool)
        m[25:35, 5:35] = True          # body on the line (y 25..35 + y0)
        if i == 2:
            m[0:6, 10:20] = True       # fragment of the line above
        wid = f"w{i}"
        words.append({"word_id": wid, "folio": "f", "line_id": "f.1", "locus_type": "P0"})
        masks[wid] = (m, 50 * i, 100)
    off = np.zeros((60, 40), bool)
    off[50:58, 5:35] = True            # a word sitting off the line
    words.append({"word_id": "w5", "folio": "f", "line_id": "f.1", "locus_type": "P0"})
    masks["w5"] = (off, 250, 100)
    for i in range(4):                 # the line above (centre 15 px higher): f.1 is not a first line
        m = np.zeros((60, 40), bool)
        m[25:35, 5:35] = True
        words.append({"word_id": f"u{i}", "folio": "f", "line_id": "f.0", "locus_type": "P0"})
        masks[f"u{i}"] = (m, 50 * i, 85)
    p = {"types": ["P"], "min_words": 3, "min_ink_px": 30, "fit_iters": 3, "huber_k": 2.0, "band_factor": 2.0,
         "guard_factor": 1.0, "core_factor": 0.5, "open_gap_factor": 4.0}
    bands = line_bands(words, masks, p)
    keep = bands["w2"].keep_components(*masks["w2"])
    assert keep[30, 20] and not keep[2, 15]
    # a tall stroke reaching from far above down through the line's core is kept (a gallows of the line)
    tall = masks["w3"][0].copy()
    tall[0:31, 2:4] = True
    k3 = bands["w3"].keep_components(tall, masks["w3"][1], masks["w3"][2])
    assert k3[1, 2] and k3[30, 3]
    assert "w5" not in bands
    # the first line has no line above: a flourish above it is kept
    assert bands["u1"].open_above and not bands["w2"].open_above
    fl = masks["u1"][0].copy()
    fl[0:6, 10:20] = True
    assert bands["u1"].keep_components(fl, masks["u1"][1], masks["u1"][2])[2, 15]
