from unittest.mock import Mock

import numpy as np
from PIL import Image
import io

from voynich_glyphs.last_word_placement import (
    after_anchor_view,
    grouped_components,
    reader_sequences,
    set_positions,
    vote_boxes,
)
from voynich_glyphs.config import Config
from voynich_glyphs.glyphs.faint_filter import cut_fingerprint


def test_native_anchor_view_clips_at_page_and_ignores_ruler():
    img = np.zeros((60, 100, 3), dtype=np.uint8)
    tile, local, image = after_anchor_view(
        img, [65, 20, 90, 40], dict(pad_widths=[0.2, 1], pad_heights=[0.5, 0.5], ruler_height=20, grid_px=10)
    )
    assert tile == (60, 10, 100, 50)
    assert local == (5, 10, 30, 30)
    assert Image.open(io.BytesIO(image)).size == (40, 60)


def test_vote_consensus_needs_two_matching_calls():
    judge = Mock()
    judge.ask.side_effect = lambda _p, _im, _schema, repeat, _cost: dict(
        parsed={"words": [{"id": 2, "xyxy": [1 + repeat, 2, 16, 20]}]}, key=str(repeat), error=None
    )
    groups, refs = vote_boxes(
        judge, "", b"", (20, 30, 50, 60), {1, 2}, dict(max_workers=2, repeats=2), dict(min_iou=0.5, min_repeats=2)
    )
    assert groups[1] is None
    assert groups[2].box == (21.5, 32, 36, 50)
    assert refs == ["0", "1"]


def test_reader_word_spanning_fold_and_unreadable_suffix():
    cfg = Config.load("configs/manuscript_v3.yaml")
    lid = "f1r.1"

    def words(reader, tokens):
        return [
            dict(reader=reader, locus_id=lid, word_index=i, eva_first=token, sta_glyphs=[token])
            for i, token in enumerate(tokens)
        ]

    t = {("IT", lid): words("IT", ["abc", "def"])}
    for rd, tokens in [("ZL", ["abcdef"]), ("GC", ["abc", "def"]), ("RF", ["abc?", "def"])]:
        t[rd, lid] = words(rd, tokens)
    wanted = {(rd, lid, 0) for rd in ("ZL", "GC", "RF")}
    linked, seq = reader_sequences(cfg, t, wanted, "IT", lid, 0, partial=True)
    assert set(linked) == {("GC", lid, 0), ("RF", lid, 0)}
    assert set(seq) == {"GC"}


def test_grouped_components_preserve_detached_mark_and_reject_wrong_count():
    binary = np.zeros((13, 25), bool)
    binary[7:10, 1:7] = binary[1:3, 2:4] = binary[6:9, 12:16] = True
    assert grouped_components(binary, [1, 1], 2) == []
    a, b = grouped_components(binary, [2, 1], 2)
    assert a.sum() == 22 and b.sum() == 12
    assert np.array_equal(a | b, binary)


def test_fingerprint_covers_true_reader_positions():
    u = dict(word_id="w", method="RF", position=0, region_x0=4, region_y0=8, region_h=1, region_w=2, rle=[0, 2])
    set_positions([u], 3)
    assert u["position"] == 3 and u["cut_fingerprint"] == cut_fingerprint([u])
