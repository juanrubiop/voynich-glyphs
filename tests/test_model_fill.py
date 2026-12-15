import csv
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voynich_glyphs.config import Config, deep_merge
from voynich_glyphs.registration import model_fill as fill
from voynich_glyphs.registration.model_tables import Target


def test_search_bounds_and_scaled_coordinates():
    view = fill.SearchView.create((110, 30, 310, 120), 100)
    assert (view.width, view.height) == (100, 45)
    assert view.s1_box((3, 5, 28, 12)) == (116, 40, 166, 54)
    a, b = (10, 4, 20, 10), (6, 2, 26, 13)
    assert fill._overlap(a, b) == 1
    assert fill._overlap(a, (20, 4, 40, 10)) == 0
    assert fill._overlap(a, (15, 5, 15, 9)) == 0


def test_corrected_links_take_priority_over_baseline_l2():
    l1 = [dict(box_index=0, it_locus_id="f1r.3", it_word_index=4)]
    l2 = [dict(box_index=0, it_locus_id="f1r.2", it_word_index=3, zl_locus_id="f1r.2", zl_word_indices=[1])]
    assert fill._anchors(l1, l2, "IT") == {"f1r.3": {(4, 0)}}
    assert not fill._anchors(l1, l2, "ZL")
    with pytest.raises(ValueError, match="already has"):
        fill._neighbours(Target(0, "f1r.3", 4, "P0", "y", "IT"), [(4, 0)])


def test_original_model_rectangle_anchors_only_its_reviewed_source_identity():
    corrected = dict(box_index=0, source_reader="ZL", line_id="fa.1", source_word_index=1,
                     it_locus_id=None, it_word_index=None)
    old = dict(box_index=0, it_locus_id=None, it_word_index=None, line_id="fa.2", zl_word_indices=[0],
               zl_locus_id="fa.2", gc_locus_id="fa.2", gc_word_indices=[2])
    assert fill._anchors([corrected], [old], "ZL") == {"fa.1": {(1, 0)}}
    assert not fill._anchors([corrected], [old], "GC")
    assert not fill._anchors([corrected], [dict(old, line_id="fa.1")], "GC")


def test_geometry_and_target_validation_before_publication(tmp_path, monkeypatch):
    cfg = Config.load("configs/manuscript_modelboxes.yaml")
    cfg = replace(cfg, data=deep_merge(cfg.data, {
        "paths": {"registration": str(tmp_path / "l1"), "qa": str(tmp_path / "qa")},
        "pilot": [{"folio": "f1r", "s1_image_id": "test"}],
        "model_fill": {"context_heights": 100., "max_search_dimension": 100,
                       "max_existing_overlap": .45, "min_ink_ratio": 1.05},
        "model_boxes": {"page_regions": {"f1r": [0., 0., 1., 1.]}},
    }))
    image_id = cfg.page("f1r")["s1_image_id"]
    lid = "f1r.10"
    words = [Target(i, lid, i, "P0", f"word{i}", "IT") for i in range(4)]
    hints = {("IT", lid, i): "" for i in (1, 2, 3)}
    linked = dict(folio="f1r", box_index=0, x=10., y=20., w=10., h=10.,
                  it_locus_id=lid, it_word_index=0, s1_image_id=image_id)
    paths = {}
    for key in ("baseline_boxes", "baseline_words"):
        paths[key] = tmp_path / (key + ".parquet")
        pq.write_table(pa.Table.from_pylist([linked]), paths[key])
    rgb = np.full((72, 96, 3), 255, np.uint8)
    rgb[21:29, 11:19] = rgb[21:29, 30:38] = 0
    monkeypatch.setattr(fill, "load_s1", lambda *_: rgb)
    monkeypatch.setattr(fill, "load_targets", lambda *_, **kw: words)
    proposals = [(0, [11, 21, 19, 29]), (1, [12, 21, 18, 29]), (2, [29, 20, 39, 30]), (3, [60, 25, 68, 32])]
    judge = SimpleNamespace(label="codex_exec:test", m={"max_workers": 2, "repeats": 2},
                            b={"est_input_tokens": 1}, est_usd=lambda *_: 0)

    def ask(prompt, *_):
        assert "Already boxed neighbour at line position [0]" in prompt
        assert "Requested words:\nf1r.10 (P0): 1=word1 2=word2 3=word3" in prompt
        return dict(error=None, parsed={"words": [dict(id=i, xyxy=b) for i, b in proposals]})

    judge.ask = ask
    result = fill.run_page(cfg, "f1r", hints, paths, judge)
    fill.publish(cfg, result, set(), judge.label)
    boxes = pq.read_table(cfg.path_of("registration") / "boxes.parquet").to_pylist()
    assert [r["it_word_index"] for r in boxes] == [2]
    audit = cfg.path_of("qa") / "model_fill/f1r.csv"
    with audit.open() as fh:
        statuses = {r["word_index"]: r["result"] for r in csv.DictReader(fh)}
    assert statuses == {"1": "raw overlaps existing box", "2": "placed", "3": "no assigned ink"}
    fill.publish(cfg, result, {("IT", lid, 2)}, judge.label)
    assert pq.read_table(cfg.path_of("registration") / "boxes.parquet").num_rows == 0
    assert "conflicting placement in two physical frames" in audit.read_text()


def test_paragraph_proposal_should_lie_between_the_two_anchored_words():
    existing = {17: (10, 4, 25, 16), 18: (63, 8, 77, 20)}
    pairs = [(5, 17), (7, 18)]
    assert fill._between_anchors((28, 8, 49, 18), pairs, existing, 3.)
    assert not fill._between_anchors((0, 7, 14, 17), pairs, existing, 3.)
    assert not fill._between_anchors((28, 70, 49, 80), pairs, existing, 3.)


def test_reviewed_split_folio_keeps_distinct_crease_words_on_their_own_frame():
    rules = Config.load("configs/model_fill_source.yaml")["model_fill"]["reviewed_frame_words"]
    targets = [Target(i, "f101v.24", i, "P0", "word", "IT") for i in [8, 9, 10]]
    for frame, visible, other in [("f101v", 9, 8), ("canvas_1006250", 8, 9)]:
        excluded, windows, hints = fill._reviewed_frame_search(frame, targets, rules, {})
        assert excluded == {other}
        assert [w["word_range"] for w in windows] == [(visible, visible)]
        assert set(hints) == {("IT", "f101v.24", visible)}
    with pytest.raises(ValueError, match="exactly one"):
        fill._reviewed_frame_search("f101v", targets, rules + rules, {})


def test_unlinked_label_uses_its_calibrated_sector_then_falls_back_to_leaf():
    t = Target(10, "fRos.32", 0, "L0", "y", "ZL")
    groups = [dict(loci=[[30, 34]], region=[.2, .4, .45, .6])]
    p = {"max_search_dimension": 200, "context_heights": 3.}
    views = fill._search_views([t], [], [], {}, (0, 0, 100, 100), p, groups, 100, 100)
    assert views[0] == (fill.SearchView((20, 40, 45, 60), 25, 20), [t], ())
    views = fill._search_views([t], [], [], {}, (50, 0, 100, 100), p, groups, 100, 100)
    assert views[0][0].tile == (50, 0, 100, 100)
    groups.append(dict(loci=[[32, 32]], region=[.21, .45, .35, .59], exclusive=True))
    views = fill._search_views([t], [], [], {}, (0, 0, 100, 100), p, groups, 100, 100)
    assert [view.tile for view, _, _ in views] == [(21, 45, 35, 59)]


def test_side_facing_ring_returns_s1_pixel_corners():
    view = fill.LeftTurn(fill.SearchView.create((110, 30, 310, 120), 100))
    assert (view.width, view.height) == (45, 100)
    box = (116, 40, 166, 54)
    assert view.local(box) == (5, 72, 12, 97)
    assert view.s1_box(view.local(box)) == box


def test_reviewed_first_occurrence_excludes_second_from_existing_anchors():
    l1 = [dict(box_index=0, it_locus_id="fa.18", it_word_index=17)]
    l2 = [dict(box_index=0, it_locus_id="fa.15", it_word_index=30, zl_locus_id="fa.15", zl_word_indices=[30, 31])]
    rules = [dict(locus_id="fa.18", source_reader=src, source_index=17, readers={"ZL": [i]})
             for src, i in [("IT", 16), ("ZL", 17)]]
    assert fill._anchors(l1, l2, "ZL", rules) == {"fa.18": {(16, 0)}}


def test_reviewed_ring_overlaps_require_track_both_neighbours_and_correct_s1_identities():
    rule = dict(s1_image_id="123", locus_id="fa.4", max_track_distance_px=5.,
                crossed_boxes=[dict(box_index=0, it_locus_id="fa.2", it_word_index=9)],
                anchors=[dict(box_index=i, it_locus_id="fa.4", it_word_index=i+3, ink_center=[20, y])
                         for i, y in [(1, 10), (2, 60)]])
    base = [dict(r, s1_image_id="123") for r in rule["anchors"] + rule["crossed_boxes"]]
    assert fill.reviewed_ring_boxes(rule, base, (10, 20, 27, 35)) == {0}
    assert not fill.reviewed_ring_boxes(rule, base, (30, 20, 47, 35))
    assert not fill.reviewed_ring_boxes(rule, base, (10, 49, 27, 66))
    base[-1]["s1_image_id"] = "321"
    with pytest.raises(ValueError, match="pinned identity"):
        fill.reviewed_ring_boxes(rule, base, (10, 20, 27, 35))


def test_overlapping_placement_runs_share_a_lock(tmp_path):
    import fcntl

    from voynich_glyphs.registration.model_fill import placement_lock

    with placement_lock(tmp_path):
        with (tmp_path / ".placement.lock").open("a") as contender:
            with pytest.raises(BlockingIOError):
                fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with placement_lock(tmp_path):
        assert (tmp_path / ".placement.lock").is_file()


def test_contained_supplemental_word_invalidates_both_positions():
    from voynich_glyphs.registration.model_geometry import Placement
    a = (10, 10, 60, 30)
    b = (12, 12, 23, 18)
    far = (65, 12, 88, 30)
    boxes = {i: Placement(rect, rect, 3, 1.) for i, rect in enumerate((a, b, far))}
    assert fill.conflicting_targets(boxes, .45) == {0: (1, 1., "refined"), 1: (0, 1., "refined")}


def test_skip_outside_attachment_only_for_reviewed_candidate():
    from voynich_glyphs.words.snap import snap_page
    ink = np.zeros((20, 50), np.uint8)
    ink[7:11, 5:9] = ink[7:11, 14:17] = ink[7:11, 26:30] = ink[7:11, 35:38] = 1
    rects = [(4, 5, 7, 9), (25, 5, 7, 9)]
    params = dict(margin_px=10, attach_margin_px=10, min_inside_fraction=.6,
                  min_component_px=3, attach_min_fraction=.8)
    boxes = snap_page(ink, rects, params, skip_attach={0})
    assert boxes[0].n_components == 1
    assert boxes[1].n_components == 2


def test_uv_locator_requires_complete_registered_window_and_preserves_pixel_grid():
    from voynich_glyphs.registration.model_fill_uv import locator_rgb
    band = np.arange(60, dtype=np.float32).reshape(6, 10)
    valid = np.ones_like(band, dtype=bool)
    tile = (4, 2, 8, 5)
    image = locator_rgb(band, valid, tile, [0, 100])
    assert image.shape == (6, 10, 3)
    assert (image[2, 4] == 0).all() and (image[4, 7] == 255).all()
    valid[3, 5] = False
    with pytest.raises(ValueError, match="incomplete"):
        locator_rgb(band, valid, tile, [0, 100])
