from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from voynich_glyphs.registration.model_geometry import (
    Vote, consensus, iou, refine_boxes, tiles, to_page, unique_positions,
)
from voynich_glyphs.registration.model_placement import (
    _targets_text, _votes, place_page, region_tiles, tile_image,
)


def test_tiling_covers_page_without_underlapping_last_crop():
    p = dict(tile_width=6, tile_height=5, overlap_x=2, overlap_y=1)
    assert tiles(3, 5, **p) == [(0, 0, 3, 5)]
    region, ts = region_tiles(24, 10, [0.25, 0, 0.875, 1], p)
    assert region == (6, 0, 21, 10)
    assert ts[0] == (6, 0, 12, 5) and ts[-1] == (15, 5, 21, 10)
    for x, y, xx, yy in ts:
        assert xx - x == 6 and yy - y == 5
    xs = sorted({t[0] for t in ts})
    ys = sorted({t[1] for t in ts})
    assert all(6 - (b - a) >= 2 for a, b in zip(xs, xs[1:]))
    assert all(5 - (b - a) >= 1 for a, b in zip(ys, ys[1:]))
    with pytest.raises(ValueError):
        tiles(10, 10, 5, 5, 0, 5)


def test_malformed_predictions_or_repeated_ids_have_no_vote():
    tile = (10, 20, 40, 50)
    assert to_page(tile, [0, 0, 30, 30]) == (10, 20, 40, 50)
    for bad in ([1, 2, 1, 3], [0, 0, 31, 31], [True, 1, 2, 3], [float("nan"), 1, 2, 3]):
        assert to_page(tile, bad) is None
    ids = [2, 3, 3, 999]
    parsed = {"words": [{"id": i, "xyxy": [1, 2, 12, 25]} for i in ids]}
    assert _votes(parsed, tile, {2, 3}, 1) == [(2, Vote(1, (11, 22, 22, 45)))]


def test_consensus_counts_distinct_repeats_and_rejects_competing_positions():
    a, b, outlier = (10, 10, 20, 20), (12, 10, 22, 20), (30, 12, 40, 22)
    v = [Vote(0, a), Vote(0, b)]
    assert consensus(v, 0.5, 2) is None
    v += [Vote(1, b), Vote(2, outlier)]
    group = consensus(v, 0.5, 2)
    assert group.box == b and group.votes == 2 and group.iou == 1
    v += [Vote(0, outlier)]
    assert consensus(v, 0.5, 2) is None
    group = consensus([Vote(0, a), Vote(1, b), Vote(2, outlier)], 0.5, 2)
    assert group.box == (11, 10, 21, 20)
    assert group.iou == pytest.approx(iou(a, group.box))


def test_refinement_finds_the_ink_in_pixel_corner_coordinates_and_skips_blank():
    ink = np.zeros((60, 80), dtype=np.float32)
    ink[12:21, 13:18] = 0.8
    ink[14:22, 20:24] = 1
    cfg = dict(margin_px=3, attach_margin_px=0, min_inside_fraction=0.5, min_component_px=3)
    boxes = [(10, 10, 22, 27), (40, 10, 60, 27)]
    assert refine_boxes(ink, boxes, cfg) == [(13, 12, 24, 22), None]


def test_native_crop_origin_survives_locator_composition():
    rgb = np.zeros((40, 70, 3), dtype=np.uint8)
    rgb[10:20, 20:30] = 255
    tile = (10, 0, 50, 30)
    overview = Image.fromarray(rgb).resize((20, 12))
    image = tile_image(rgb, tile, (0, 0, 70, 40), overview,
                       dict(grid_px=10, ruler_font_px=10, map_outline_px=1, jpeg_quality=100))
    content = np.asarray(Image.open(BytesIO(image)))
    # The white square retains its original extent and tile-local offset to within JPEG quantization.
    yy, xx = np.where(content[:30, :40, 0] > 128)
    assert (xx.min(), yy.min(), xx.max() + 1, yy.max() + 1) == (10, 10, 20, 20)


class StubJudge:
    m = {"max_workers": 2, "repeats": 3}
    b = {"est_input_tokens": 1}

    def __init__(self):
        self.seen = []

    def est_usd(self, _tokens):
        return 0

    def ask(self, prompt, image, schema, repeat, est_usd):
        self.seen.append((prompt, repeat))
        if repeat == 1 and self.seen.count((prompt, repeat)) == 1:
            return {"error": "connection failed"}
        return {"error": None, "parsed": {"words": [{"id": 0, "xyxy": [12, 8, 24, 18]}]}}


def test_place_page_calls_judge_for_each_repeat_and_refines(monkeypatch):
    monkeypatch.setattr("voynich_glyphs.registration.model_placement.paragraph_tiles", lambda *args: None)
    p = dict(tile_width=64, tile_height=48, overlap_x=8, overlap_y=8, overview_width=30,
             grid_px=10, ruler_font_px=10, map_outline_px=1, jpeg_quality=90, min_iou=0.5,
             min_repeats=2, duplicate_iou=0.8, call_attempts=2, page_regions={}, prompt="Find the words")
    cfg = {"model_boxes": p, "registration": {"ink_proxy": {"channel": 1, "blackhat_kernel_px": 9}},
           "words": {"snap": dict(min_inside_fraction=0.5, min_component_px=2, margin_px=3,
                                  attach_margin_px=0)}}
    rgb = np.full((48, 64, 3), 255, dtype=np.uint8)
    rgb[10:15, 13:23] = 0
    targets = [SimpleNamespace(index=0, text="chor", locus_id="f1r.1", locus_type="P0",
                               sep_before="line_start", clock_hint=None),
               SimpleNamespace(index=1, text="ot", locus_id="f1r.1", locus_type="P0",
                               sep_before="drawing", clock_hint=None)]
    assert "0=chor <-> 1=ot" in _targets_text(targets)
    judge = StubJudge()
    result = place_page(rgb, "f1r", targets, cfg, judge)
    assert sorted(r for _, r in judge.seen) == [0, 1, 1, 2]
    assert set(result) == {0}
    assert result[0].votes == 3 and result[0].consensus_iou == 1
    assert result[0].raw == (12, 8, 24, 18)
    assert result[0].refined == (13, 10, 23, 15)


def test_ambiguous_nearby_ids_are_withheld_together():
    boxes = {0: (2, 5, 15, 16), 1: (1, 5, 16, 16), 2: (17, 7, 33, 18)}
    assert unique_positions(boxes, 0.8) == {2}


def test_prompt_carries_clock_hint_once_for_the_whole_locus():
    words = [SimpleNamespace(index=i, text="chor", locus_id="f1r.3", locus_type="Cc",
                             sep_before="space", clock_hint="10:30") for i in [3, 4]]
    text = _targets_text(words)
    assert text.count("10:30") == 1
    assert "3=chor 4=chor" in text


def test_locus_regions_keep_ids_in_overlapping_views_and_validate_coverage():
    from voynich_glyphs.registration.model_placement import locus_tiles
    words = [SimpleNamespace(index=n, locus_id=f"f1r.{1 + n // 2}", word_index=n % 2) for n in range(4)]
    groups = [dict(region=[.2, 0, .7, .5], loci=[[1, 2]], word_range=[0, 0], hint="left"),
              dict(region=[.4, .2, .8, 1], loci=[[1, 1], [2, 2]], hint="right")]
    views = locus_tiles(100, 50, (20, 0, 80, 50), words, groups)
    assert views[0] == ((20, 0, 70, 25), [words[0], words[2]], "left")
    assert views[1] == ((40, 10, 80, 50), words, "right")
    with pytest.raises(ValueError, match="omit"):
        locus_tiles(100, 50, (20, 0, 80, 50), words, groups[:1])
    with pytest.raises(ValueError, match="outside"):
        locus_tiles(100, 50, (30, 0, 80, 50), words, groups)
    with pytest.raises(ValueError, match="no tokens"):
        locus_tiles(100, 50, (20, 0, 80, 50), words, [{**groups[0], "loci": [[3, 4]]}])
