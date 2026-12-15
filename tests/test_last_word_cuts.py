import numpy as np
import pytest

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.last_word_cuts import (
    dominant_initial,
    fit_extent,
    foreign_mask,
    select_cuts,
    unclaimed_components,
)
from voynich_glyphs.glyphs.segment import Model


def claim(word_id, mask, x, y):
    h, w = mask.shape
    return dict(
        word_id=word_id,
        x_min=x,
        y_min=y,
        x_max=x + w,
        y_max=y + h,
        region_x0=x,
        region_y0=y,
        region_w=w,
        region_h=h,
        rle=rle.encode(mask),
    )


def test_clip_foreign_claims_and_archive_to_extent():
    mask = np.array([[1, 0], [1, 1]], bool)
    rows = [claim("self", mask, 0, 0), claim("elsewhere", mask, 2, 1), claim(None, mask, 0, 2)]
    actual = foreign_mask(rows, "self", (1, 1, 4, 4))
    assert actual.tolist() == [[False, True, False], [False, True, True], [True, False, False]]


def test_rejects_foreign_body_even_if_large_rim_remains():
    ink = np.zeros((10, 15), bool)
    ink[2:8, 2:8] = True
    ink[3:7, 11:14] = True
    foreign = np.zeros_like(ink)
    foreign[2:7, 2:8] = True
    result = unclaimed_components(ink, foreign, {"min_component_px": 4, "min_unclaimed_fraction": 0.6})
    assert result.sum() == 12
    assert not result[:, :10].any()


def test_gallows_order_uses_stem_below_long_crossbar():
    mask = np.zeros((30, 70), bool)
    mask[3:25, 10:12] = True
    mask[3:5, 10:57] = True
    mask[19:24, 4:6] = True  # unrelated flourish to its left
    mask[19:24, 19:23] = True
    mask[19:24, 37:44] = True
    cfg = Config.load("configs/manuscript_v3_last.yaml")
    initial, rest = dominant_initial(mask, cfg["last_word_cuts"]["gallows"])
    assert initial[3, 56] and initial[24, 10]
    assert rest[:, :19].sum() == 0
    assert rest.sum() == (4 + 7) * 5


def test_fit_extent_complete_sequence_and_resolvable_edges():
    cfg = Config.load("configs/manuscript_v3_last.yaml")
    word = {"word_id": "synthetic", "folio": "f1r", "rf_locus_id": "f1r.1"}
    ink = np.zeros((40, 75), np.float32)
    ink[7:31, 6:13] = 1
    ink[6:30, 36:44] = 1
    model = Model({}, 0.5, 1.0, 1.0, 0.0, {})
    seqs = {"RF": (["A1", "A1"], [1, 1], "1:1")}
    units, paths, decisions = fit_extent(cfg, word, (0, 0, 75, 40), ink, np.zeros_like(ink, bool), seqs, model)
    assert decisions == {"RF": "candidate"}
    assert [u["position"] for u in units] == [0, 1]
    assert all(u["config_hash"] == cfg.hash and u["locus_id"] == "f1r.1" for u in units)
    assert len({u["cut_fingerprint"] for u in units}) == 1
    assert {e for u in units for e in u["edge_ids"]} == {e["edge_id"] for e in paths}
    assert [u["area"] for u in units] == [168, 192]
    units, _, _ = fit_extent(cfg, word, (0, 0, 75, 40), ink, ink.astype(bool), seqs, model)
    assert not units


def test_overlapping_candidate_words_cannot_both_publish():
    rows = [
        dict(claim(wid, np.ones((2, 2), bool), 0, 0), folio="f1r", cut_fingerprint=wid) for wid in ("one", "two")
    ]
    assert select_cuts(rows, {"one"}) == rows[:1]
    with pytest.raises(ValueError, match="another new word"):
        select_cuts(rows, {"one", "two"})


def test_ring_order_can_run_right_to_left():
    from voynich_glyphs.last_word_cuts import diagram_extent

    cfg = Config.load("configs/manuscript_v3_last.yaml")
    centre = dict(box_x=40, box_y=40, box_w=15, box_h=9, order_in_line=1, locus_type="Cc")
    neighbours = {0: dict(centre, box_x=65), 2: dict(centre, box_x=10)}
    [(variant, bounds, axis)] = diagram_extent(centre, neighbours, (100, 100), cfg["last_word_cuts"])
    assert variant == "ring_extent" and bounds[0] < centre["box_x"]
    assert np.allclose(axis, (-1, 0))


def test_short_pair_rejects_clipped_component():
    from voynich_glyphs.last_word_cuts import nearby_pair

    p = Config.load("configs/manuscript_v3_last.yaml")["last_word_cuts"]["short_pair"]
    mask = np.zeros((50, 80), bool)
    mask[14:34, 24:34] = True
    mask[15:35, 38:49] = True
    mask[16:36, :3] = True
    selected = nearby_pair(mask, mask.shape, p)
    assert selected.sum() == 420
    mask[15:35, 38:49] = False
    assert nearby_pair(mask, mask.shape, p) is None


def test_prefix_requires_two_identical_native_donors(monkeypatch):
    from types import SimpleNamespace
    from voynich_glyphs import last_word_cuts as cuts
    from voynich_glyphs.glyphs.faint_filter import cut_fingerprint

    cfg = Config.load("configs/manuscript_v3_last.yaml")
    row = dict(
        claim("word", np.ones((3, 4), bool), 1, 2),
        folio="f1r",
        method="RF",
        label="C2",
        position=0,
        unit_id="rf-id",
        edge_ids=["edge"],
        recovered_px=0,
        config_hash="old",
        recover_config_hash="reviewed",
    )
    rows = [row, dict(row, method="GC", unit_id="gc-id")]
    monkeypatch.setattr(cuts.pq, "read_table", lambda *args, **kwargs: SimpleNamespace(to_pylist=lambda: rows))
    monkeypatch.setattr(cuts, "page_claims", lambda *args: [])
    word = dict(word_id="word", folio="f1r", zl_locus_id="f1r.1", zl_word_indices=[1])
    key = "ZL", "f1r.1", 1
    select = dict(word_id="word", reader="ZL", donors=["RF", "GC"], fingerprint=cut_fingerprint([row]))
    args = (cfg, cfg, [word], {key: ["C2", "A3", "F1"]}, {key: {"word"}}, select)
    _, unit, evidence = cuts.donor_prefix(*args)
    assert unit["method"] == "ZL" and unit["position"] == 0 and unit["rle"] == row["rle"]
    assert {e["donor_unit_id"] for e in evidence} == {"rf-id", "gc-id"}
    rows[0] = dict(row, label="A1")
    with pytest.raises(ValueError, match="donor mask, sign or source changed"):
        cuts.donor_prefix(*args)
