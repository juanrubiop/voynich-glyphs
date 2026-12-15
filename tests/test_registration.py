"""Unit tests for L1/L2 building blocks on synthetic data (no page images needed)."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voynich_glyphs.config import REPO_ROOT, Config
from voynich_glyphs.registration.fit import Field, coverage, global_fit, pick, refine_lines, score_map
from voynich_glyphs.registration.run_boxes import WritingMask
from voynich_glyphs.registration.run_s2 import s1_to_ref_maps
from voynich_glyphs.registration.s2 import apply_h, ecc_affine, sift_match
from voynich_glyphs.textalign import AlignCosts, align, levenshtein, norm_dist
from voynich_glyphs.words.snap import page_threshold, snap_page

RNG = np.random.default_rng(20261209)


# -- text alignment -------------------------------------------------------------------
def test_levenshtein_and_norm_dist():
    assert levenshtein("kitten", "sitting") == 3
    assert norm_dist("", "") == 0.0 and norm_dist("ab", "ab") == 0.0 and norm_dist("ab", "cd") == 1.0


def test_align_merge_split_and_gap():
    c = AlignCosts(gap=0.7, group_penalty=0.15, max_group=3)
    ops = align(["qokal", "ol", "chedy", "dar"], ["qokal", "olchedy", "d", "ar", "extra"], c)
    assert [(o.a, o.b, o.kind) for o in ops] == [
        ((0,), (0,), "1:1"), ((1, 2), (1,), "merge"), ((3,), (2, 3), "split"), ((), (4,), "unmatched")]


def test_align_band_limits_lattice():
    c = AlignCosts(gap=0.7, group_penalty=0.15, max_group=2, band=1)
    with pytest.raises(ValueError):
        align(["a"] * 5, ["a"], c)


# -- box registration -------------------------------------------------------------------
def test_writing_mask_uses_pinned_snapshot_after_l9_replacement(tmp_path):
    row = dict(s1_image_id="123", x0=0, x1=1, y0=0, y1=1, rle=[0, 1], verdict="writing", origin="pointed")
    source = tmp_path / "candidates.parquet"
    pq.write_table(pa.Table.from_pylist([row, dict(row, x0=1, x1=2, verdict="drawing")]), source)
    pin = hashlib.sha256(source.read_bytes()).hexdigest()
    mask = dict(candidates=source.name, sha256=pin, pages=["f1r"], verdicts=["writing"],
                origins=["pointed"], dilate_px=0)
    cfg = Config({"registration": {"boxes": {"writing_mask": mask}}, "paths": {"processed": "refit"},
                  "pilot": [{"folio": "f1r", "s1_image_id": "123"}]}, tmp_path / "refit.yaml", tmp_path)
    expected = [[1, 0]]
    assert WritingMask(cfg).mask("f1r", (1, 2)).tolist() == expected

    snapshot = cfg.path_of("processed") / "inputs" / pin / source.name
    snapshot.parent.mkdir(parents=True)
    source.rename(snapshot)
    source.write_bytes(b"later L9 generation")
    assert WritingMask(cfg).mask("f1r", (1, 2)).tolist() == expected
    snapshot.write_bytes(b"damaged snapshot")
    with pytest.raises(ValueError, match="SHA-256"):
        WritingMask(cfg)


def test_refit_cache_replay_preserves_a_conflicting_destination(tmp_path):
    dest = tmp_path / "candidates.parquet"
    dest.write_bytes(b"existing file")
    result = subprocess.run([REPO_ROOT / "scripts/restore_refit_snapshot.sh", dest],
                            env=dict(os.environ, PYTHON=sys.executable, LC_ALL="C"), capture_output=True)
    assert result.returncode != 0
    assert b"FAILED" in result.stdout
    assert dest.read_bytes() == b"existing file"


def _page(rects_s1, shape):
    """Synthetic ink proxy: random strokes inside each rectangle."""
    ink = np.zeros(shape, np.float32)
    for x, y, w, h in rects_s1:
        for _ in range(int(w * h / 150)):
            px, py = RNG.uniform(x, x + w), RNG.uniform(y + h * 0.2, y + h * 0.8)
            cv2.circle(ink, (int(px), int(py)), 3, 0.8, -1)
    return ink


def _layout(n_lines=12, words=6, frame=(1000, 1500)):
    rects = []
    for i in range(n_lines):
        x = 80
        for j in range(words):
            w = RNG.uniform(60, 130)
            rects.append((x, 150 + i * 90, w, 50))
            x += w + 25
    return rects


def test_global_fit_recovers_similarity():
    frame = _layout()
    s, tx, ty = 2.4, 130.0, 85.0
    s1 = [(s * x + tx, s * y + ty, s * w, s * h) for x, y, w, h in frame]
    ink = _page(s1, (3700, 2800))
    work = cv2.resize(ink, (ink.shape[1] // 4, ink.shape[0] // 4), interpolation=cv2.INTER_AREA)
    gf = global_fit(work, frame, 3700, 1500, 4, _G)
    assert abs(gf.scale - s) / s < 0.01
    assert abs(gf.tx - tx) < 12 and abs(gf.ty - ty) < 12


_G = {"scale_range": [0.9, 1.1], "scale_steps": 31, "fine_span": 0.01, "fine_steps": 11, "blur_px": 8,
      "centre_window": 0.1, "peaks_per_scale": 5, "peak_separation_px": 160, "min_ncc_share": 0.4,
      "fine_radius_px": 40}


def test_global_fit_rescore_and_x_window_pick_among_candidates():
    """With a rescore the kept candidate is the best-scoring one, not the best NCC; an x window outside
    the true position moves the fit into the window."""
    frame = _layout()
    s, tx, ty = 2.4, 130.0, 85.0
    s1 = [(s * x + tx, s * y + ty, s * w, s * h) for x, y, w, h in frame]
    ink = _page(s1, (3700, 2800))
    work = cv2.resize(ink, (ink.shape[1] // 4, ink.shape[0] // 4), interpolation=cv2.INTER_AREA)
    fw = max(x + w for x, y, w, h in frame)
    true_cx = (tx + s * fw / 2) / 2800
    # rescore preferring frames further right than the truth: the kept fit moves right of it
    gf = global_fit(work, frame, 3700, 1500, 4, _G, fw, rescore=lambda rs: rs[0][0])
    assert gf.tx > tx + 100
    # x window to the right of the true centre: the fit's centre lands inside the window
    win = (true_cx + 0.05, true_cx + 0.15)
    gf = global_fit(work, frame, 3700, 1500, 4, _G, fw, win)
    cx = (gf.tx + gf.scale * fw / 2) / 2800
    assert win[0] - 0.01 <= cx <= win[1] + 0.01


def test_refine_lines_follows_smooth_field_not_neighbouring_lines():
    rects = [(x * 2.4, y * 2.4, w * 2.4, h * 2.4) for x, y, w, h in _layout()]
    lines = [rects[i:i + 6] for i in range(0, len(rects), 6)]
    true = [(4.0 + 0.002 * r[0][1], -6.0 + 0.003 * r[0][1]) for r in lines]  # smooth in y
    moved = [[(x + d[0], y + d[1], w, h) for x, y, w, h in ln] for ln, d in zip(lines, true)]
    ink = _page([r for ln in moved for r in ln], (3700, 2800))
    ink_r = cv2.resize(ink, (1400, 1850), interpolation=cv2.INTER_AREA)
    p = {"search_px": 60, "pad_px": 24, "blur_px": 4, "min_score": 0.0, "field_degree": 2, "iterations": 4,
         "prior_sigma_px": 15, "prior_weight": 0.1, "huber_px": 10, "huber_iters": 5}
    maps = [score_map(ink_r, ln, 2, p) for ln in lines]
    shifts, _ = refine_lines(maps, 3700.0, p)
    err = [np.hypot(sh.dx - d[0], sh.dy - d[1]) for sh, d in zip(shifts, true)]
    assert max(err) <= 6.0  # refinement grid is 2 S1 px; neighbouring lines are 216 px away


def test_pick_prior_and_flat_window():
    m = score_map(np.zeros((200, 200), np.float32), [(50, 50, 40, 20)], 2,
                  {"search_px": 10, "pad_px": 8, "blur_px": 0, "min_score": 0})
    s = pick(m, (3.0, -2.0), 8, 0.1, 0.0)
    assert not s.accepted and (s.dx, s.dy) == (3.0, -2.0)


def test_field_fit_recovers_polynomial():
    x, y = RNG.uniform(0, 3000, 200), RNG.uniform(0, 4000, 200)
    dx, dy = 2 + 0.001 * x, -1 + 0.0005 * y
    f = Field(2, 4000.0)
    f.fit(x, y, dx, dy, np.ones(200), huber_px=5, iters=3)
    px, py = f(x, y)
    assert np.allclose(px, dx, atol=1e-6) and np.allclose(py, dy, atol=1e-6)


def test_coverage_prefers_boxes_on_ink():
    ink = np.zeros((400, 400), np.float32)
    ink[100:140, 100:200] = 1.0
    on, off = coverage(ink, [(100, 100, 100, 40), (100, 180, 100, 40)], 1, 12)
    assert on == np.inf and np.isnan(off)
    ink[180:220, 90:210] = 0.2
    on2, off2 = coverage(ink, [(100, 100, 100, 40), (100, 180, 100, 40)], 1, 12)
    assert on2 > 1 and off2 > 0


# -- snapping -------------------------------------------------------------------
def test_snap_assigns_each_component_to_one_box():
    b = np.zeros((300, 400), np.uint8)
    b[100:130, 50:150] = 1    # word 1
    b[100:130, 200:300] = 1   # word 2
    b[60:131, 140:146] = 1    # tall stroke mostly inside box 1
    rects = [(40, 90, 120, 50), (190, 90, 120, 50)]
    s1, s2 = snap_page(b, rects, {"min_inside_fraction": 0.5, "min_component_px": 5, "margin_px": 40,
                                  "attach_margin_px": 0, "attach_min_fraction": 0.8})
    assert s1.snapped and s2.snapped and s1.n_components == 1 and s2.n_components == 1
    assert s1.rect == (50.0, 60.0, 100.0, 71.0) and s2.rect == (200.0, 100.0, 100.0, 30.0)
    proxy = np.where(b > 0, 0.8, 0.05).astype(np.float32)
    t = page_threshold(proxy, rects)
    assert np.array_equal(proxy >= t, b > 0)


# -- S2 -------------------------------------------------------------------
def _texture(shape):
    t = cv2.GaussianBlur(RNG.random(shape).astype(np.float32), (0, 0), 3)
    return (t - t.min()) / (t.max() - t.min())


def test_ecc_affine_recovers_shift():
    ref = _texture((800, 1000))
    a = np.array([[1.001, 0.0, 6.0], [0.0, 0.999, -4.0]], np.float32)  # band px -> ref px
    band = cv2.warpAffine(ref, a, (1000, 800), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT)
    p = {"factor": 2, "blur_px": 1.0, "iterations": 200, "eps": 1e-7, "gauss_size": 5, "min_cc": 0.5}
    fit = ecc_affine(ref, band, p)
    assert fit.confident
    pts = np.array([[100.0, 100.0], [900.0, 700.0]])
    assert np.abs(apply_h(fit.affine, pts) - apply_h(np.vstack([a, [0, 0, 1]]), pts)).max() < 1.0


def test_sift_match_recovers_rotation_and_scale():
    src = _texture((900, 1200))
    h = np.array([[0.0, -0.52, 900.0], [0.52, 0.0, 50.0], [0, 0, 1]])
    dst = cv2.warpPerspective(src, h, (900, 750))
    p = {"clahe_clip": 2.0, "clahe_tiles": 8, "nfeatures": 5000, "ratio": 0.75, "ransac_px": 2.0,
         "ransac_iters": 5000, "ransac_confidence": 0.999, "min_inliers": 30}
    m = sift_match(src, dst, 1, 1, p, affine=False)
    pts = np.array([[200.0, 200.0], [1000.0, 700.0]])
    assert np.abs(apply_h(m.model, pts) - apply_h(h, pts)).max() < 2.0


def test_s1_to_ref_maps_are_corner_aligned():
    h = np.diag([2.0, 2.0, 1.0])  # ref px -> S1 px
    mx, my = s1_to_ref_maps((50, 80), h, None, 0.5, 16)
    # output pixel (u, v) is S1 (2u, 2v), i.e. reference (u, v)
    assert np.allclose(mx[10, 37], 37.0, atol=1e-4) and np.allclose(my[49, 3], 49.0, atol=1e-4)


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_dihedral_ecc_recovers_orientation(k, flip):
    from voynich_glyphs.registration.s2 import dihedral_ecc
    ref = _texture((600, 800))
    img = np.ascontiguousarray(np.rot90(np.fliplr(ref) if flip else ref, -k))  # ref = rot90(img, k) [after flip]
    if flip:
        img = np.ascontiguousarray(np.fliplr(np.rot90(ref, -k)))
    p = {"factor": 2, "ecc_factors": [2, 1], "blur_px": 1.0, "max_aspect_mismatch": 0.02, "iterations": 100,
         "eps": 1e-6, "gauss_size": 5, "min_cc": 0.5}
    fit = dihedral_ecc(img, ref, p)
    assert fit.confident
    # every image pixel must land on the reference pixel holding the same value
    ys, xs = RNG.integers(5, img.shape[0] - 5, 20), RNG.integers(5, img.shape[1] - 5, 20)
    q = np.rint(apply_h(fit.affine, np.c_[xs, ys].astype(float))).astype(int)
    assert np.allclose(ref[q[:, 1], q[:, 0]], img[ys, xs], atol=0.02)


def test_dihedral_ecc_handles_reduced_copy():
    from voynich_glyphs.registration.s2 import dihedral_ecc
    ref = _texture((800, 1200))
    img = cv2.resize(np.ascontiguousarray(np.rot90(ref, 1)), (200, 300), interpolation=cv2.INTER_AREA)
    p = {"factor": 4, "ecc_factors": [4, 2], "blur_px": 1.0, "max_aspect_mismatch": 0.02, "iterations": 100,
         "eps": 1e-6, "gauss_size": 5, "min_cc": 0.5}
    fit = dihedral_ecc(img, ref, p)
    assert fit.confident
    # image corner (0,0) centre maps near the reference point it was averaged from
    p0 = apply_h(fit.affine, np.array([[100.0, 150.0]]))[0]
    expected = apply_h(np.linalg.inv(np.array([[0, 1, 0], [-1, 0, 1199], [0, 0, 1.0]])),
                       np.array([[100 * 4 + 1.5, 150 * 4 + 1.5]]))[0]
    assert np.hypot(*(p0 - expected)) < 4


def test_snap_second_pass_attaches_pieces_just_outside_a_box():
    b = np.zeros((200, 300), np.uint8)
    b[100:120, 50:150] = 1    # word body inside the box
    b[70:85, 60:70] = 1       # a head sticking out above the box (outside it entirely)
    b[10:190, 200:203] = 1    # a long drawing stroke passing near the box
    rects = [(40, 90, 120, 40)]
    p = {"min_inside_fraction": 0.5, "min_component_px": 5, "margin_px": 40, "attach_margin_px": 24,
         "attach_min_fraction": 0.8}
    (s,) = snap_page(b, rects, p)
    assert s.n_components == 2 and s.rect[1] == 70.0       # head attached, stroke not
    (s0,) = snap_page(b, rects, dict(p, attach_margin_px=0))
    assert s0.n_components == 1
