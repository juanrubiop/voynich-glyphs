"""Audit the bounded exception for two different lines sharing a fitted rectangle."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from voynich_glyphs.config import Config, deep_merge
from voynich_glyphs.registration import model_fill_retry as retry
from voynich_glyphs.registration.model_geometry import Placement
from voynich_glyphs.registration.model_tables import Target


def test_reviewed_retry_checks_raw_and_resnapped_geometry(monkeypatch):
    cfg = Config.load("configs/model_fill_source.yaml")
    cfg = replace(cfg, data=deep_merge(cfg.data, {"model_fill": {"min_ink_ratio": 1.05}}))
    frame, locus = "f106r", "f106r.29"
    spec = dict(reader="ZL", locus=locus, anchor_indices=[0, 3], word_indices=[1, 2],
                s1_image_id=cfg.page(frame)["s1_image_id"], max_center_offset_heights=.4, min_snap_iou=.5,
                conflict_box=dict(box_index=263, it_locus_id="f106r.30", it_word_index=1, text="lkaiin"))
    source = [Target(i, locus, i, "P0", w, "ZL") for i, w in enumerate(["first", "one", "two", "last"])]
    left, right = (10, 40, 35, 60), (135, 40, 160, 60)
    old = {263: (43, 45, 98, 79), 262: (100, 75, 120, 90)}
    first, second = (42, 40, 69, 60), (80, 40, 105, 60)
    old_result = {0: Placement(left, left, 3, 1.), 3: Placement(right, right, 3, 1.)}
    l2 = [dict(**spec["conflict_box"], box_text="lkaiin", x=44, y=42, w=57, h=40)]
    image = np.full((120, 180, 3), 255, dtype=np.uint8)
    audit = {t.index: {"word_index": t.word_index, "locus_id": locus, "reader": t.reader} for t in source}
    reasons = {1: "not returned", 2: "not returned"}
    judge = SimpleNamespace(m={"repeats": 3}, label="test")

    def proposals(rgb, frame, cfg, judge, jobs, repeats, *, reasons, accept_raw, existing, prefer_over):
        assert prefer_over == {1: 0, 2: 0}
        assert len(list(jobs)) == repeats == 3
        assert set(existing) == {left, right, *old.values()}
        assert not accept_raw(1, (44, 66, 75, 83))  # wrong line, in the exception box
        assert not accept_raw(1, (11, 42, 32, 58))  # previously accepted word
        assert accept_raw(1, first) and accept_raw(2, second)
        return {1: Placement(first, first, 3, 1.), 2: Placement(second, second, 3, 1.)}

    monkeypatch.setattr(retry, "collect_placements", proposals)
    monkeypatch.setattr(retry, "refine_boxes", lambda ink, boxes, snap, **kw: [*boxes[:-1], (80, 40, 84, 45)])
    monkeypatch.setattr(retry, "make_page", lambda cfg, f, rgb, t, kept, model:
                        SimpleNamespace(box_rows=[{"box_index": i, "coverage_word": 2.} for i in kept]))
    kept = retry.retry_conflict(cfg, frame, spec, image, old, l2, source, old_result, judge, audit, reasons)
    assert set(kept) == {1}
    assert set(old_result) == {0, 3}
    assert audit[1]["raw_overlap"] >= cfg["model_fill"]["max_existing_overlap"]
    assert audit[1]["reviewed_conflict_box"] == audit[1]["raw_neighbour"] == 263
    assert reasons == {1: "placed", 2: "unstable exclusive ink in reviewed gap"}
    with pytest.raises(ValueError, match="identity"):
        retry.retry_conflict(cfg, frame, spec, image, old, [dict(l2[0], it_word_index=2)],
                             source, old_result, judge, audit, reasons)


def test_only_the_named_competitor_yields_an_equal_component():
    from voynich_glyphs.words.snap import reviewed_snap_ties, snap_page

    spec = dict(locus="f.2", reader="ZL", s1_image_id="s1", word_indices=[1, 2],
                conflict_box=dict(box_index=5, it_locus_id="f.3", it_word_index=1, text="low"))
    old = dict(box_index=5, it_locus_id="f.3", it_word_index=1, box_text="low", s1_image_id="s1",
               box_source="fitted")
    add = dict(box_index=6, line_id="f.2", source_reader="ZL", source_word_index=1, box_source="model_fill")
    ties = reviewed_snap_ties([old, add], spec)
    assert ties == {1: 0}
    assert not reviewed_snap_ties([old, dict(add, source_word_index=9)], spec)

    mask = np.zeros((30, 30), np.uint8)
    mask[9:12, 12:16] = mask[18:21, 12:16] = 1
    old_rect, new_rect = (7., 8., 13., 15.), (9., 7., 8., 7.)
    p = dict(Config.load("configs/model_fill_source.yaml")["words"]["snap"], min_component_px=1)
    plain = snap_page(mask, [old_rect, new_rect], p)
    assert plain[0].n_components == 2 and not plain[1].snapped
    split = snap_page(mask, [old_rect, new_rect], p, prefer_over=ties)
    assert [w.n_components for w in split] == [1, 1]
    assert split[1].rect[1] < split[0].rect[1]
    # A prior third box keeps the tie despite both reviewed rectangles containing its ink.
    three = snap_page(mask, [new_rect, old_rect, new_rect], p, prefer_over={2: 1})
    assert three[0].snapped and not three[2].snapped


def test_reviewed_same_line_anchors_read_the_corrected_it_ids():
    from voynich_glyphs.registration.model_fill_retry import reviewed_anchors

    spec = {"reader": "IT", "locus": "f.7", "anchor_indices": [3, 5]}
    before = dict(box_index=55, box_text="a", it_locus_id="f.7", it_word_index=3)
    after = dict(box_index=56, box_text="b", it_locus_id="f.7", it_word_index=5)
    occupied = {55: (0, 0, 10, 4), 56: (20, 0, 36, 4)}
    assert reviewed_anchors(spec, [before, after], occupied, {}) == [("a", occupied[55]), ("b", occupied[56])]
    assert not reviewed_anchors(spec, [before, dict(after, it_word_index=4)], occupied, {})
