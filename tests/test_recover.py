import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from voynich_glyphs.recover.attach import Box, Piece, attach, union_region
from voynich_glyphs.recover.run import pruned_edges
from voynich_glyphs.recover import run as recover_run
from voynich_glyphs.recover.attach import part_hash

P = {"max_gap_body": 1.0, "min_band_share": 0.5, "vertical_pad_body": 0.25, "min_vertical_overlap": 0.5,
     "min_part_px": 20}


def _piece(cid, x0, y0, w, h):
    return Piece(cid, "f1r", x0, y0, np.ones((h, w), bool))


def test_piece_on_the_line_attaches_to_the_nearest_word():
    boxes = [Box("a", 100, 100, 200, 130), Box("b", 300, 100, 400, 130)]
    parts, rows = attach([_piece("p", 205, 105, 10, 20)], boxes, 30.0, P)
    assert rows[0]["status"] == "attached" and rows[0]["word_ids"] == ["a"]
    assert len(parts) == 1 and parts[0].word_id == "a" and parts[0].mask.sum() == 200


def test_piece_off_the_line_or_too_far_stays_unattached():
    boxes = [Box("a", 100, 100, 200, 130)]
    _, rows = attach([_piece("above", 120, 40, 10, 20), _piece("far", 260, 105, 10, 20)], boxes, 30.0, P)
    assert [r["status"] for r in rows] == ["unattached", "unattached"]


def test_piece_spanning_two_words_is_split_and_small_parts_merge():
    boxes = [Box("a", 100, 100, 200, 130), Box("b", 220, 100, 320, 130)]
    parts, rows = attach([_piece("span", 190, 105, 40, 20)], boxes, 30.0, P)
    assert rows[0]["status"] == "split" and set(rows[0]["word_ids"]) == {"a", "b"}
    assert sum(p.mask.sum() for p in parts) == 800
    # 22 px wide: the last 2 columns are nearer "b" (40 px), below min_part_px, so they rejoin "a"
    parts, rows = attach([_piece("edge", 190, 105, 22, 20)], boxes, 30.0, {**P, "min_part_px": 50})
    assert rows[0]["status"] == "attached" and parts[0].word_id == "a" and parts[0].mask.sum() == 440


def test_union_region_and_recovered_pixels():
    own = np.zeros((10, 10), bool)
    own[2:8, 2:8] = True
    parts, _ = attach([_piece("p", 15, 3, 4, 4)], [Box("a", 0, 0, 10, 10)], 10.0, P)
    x0, y0, union, rec = union_region(0, 0, own, parts)
    assert (x0, y0) == (0, 0) and union.shape == (10, 19)
    assert rec.sum() == 16 and union.sum() == 36 + 16 and not rec[:, :10][own].any()


def test_pruned_edges_are_in_page_pixels():
    class Cfg(dict):
        pass
    cfg = Cfg(strokes={"prune": {"spur_px": 0, "min_isolated_px": 0}})
    m = np.zeros((9, 30), bool)
    m[3:6, 2:28] = True
    rows = pruned_edges(cfg, {"layer_version": "t"}, "w", 100, 50, m)
    xs = np.concatenate([r["path_x"] for r in rows])
    ys = np.concatenate([r["path_y"] for r in rows])
    assert rows and xs.min() >= 100 and xs.max() <= 130 and ys.min() >= 50 and ys.max() <= 59


def test_band_decides_the_line_and_ignores_open_above():
    from voynich_glyphs.wordink import Band
    band = Band(a=115.0, b=0.0, half=20.0, core=8.0, open_above=True)  # line centre y = 115
    boxes = [Box("a", 100, 100, 200, 130, band)]
    _, rows = attach([_piece("on", 205, 108, 10, 14), _piece("line_above", 120, 60, 10, 14)], boxes, 30.0, P)
    assert [r["status"] for r in rows] == ["attached", "unattached"]


def test_ring_band_rejects_recovered_pieces_on_far_side_of_same_ring():
    from voynich_glyphs.wordink import RingBand
    band = RingBand(cx=100, cy=100, radius=80, half=8, core=4)
    boxes = [Box("a", 86, 10, 112, 30, band)]
    _, rows = attach([_piece("near", 114, 18, 5, 5), _piece("far", 100, 178, 5, 5)], boxes, 20, P)
    assert [r["status"] for r in rows] == ["attached", "unattached"]


def test_projection_split_along_an_axis_matches_the_horizontal_one_when_rotated():
    from voynich_glyphs.glyphs.baseline import projection_split, projection_split_axis
    p = {"smooth_px": 1.0, "valley_ratio": 0.35, "min_width_px": 4}
    m = np.zeros((20, 60), bool)
    m[5:15, 5:20] = True
    m[9:11, 20:30] = True  # thin joint
    m[5:15, 30:45] = True
    assert len(projection_split(m, p)) == len(projection_split_axis(m.T, (0.0, 1.0), p)) == 2
    assert all(a.sum() == b.T.sum() for a, b in zip(projection_split(m, p), projection_split_axis(m.T, (0.0, 1.0), p)))


def test_optional_attachment_rejections_reach_only_the_reviewed_word(tmp_path, monkeypatch):
    """Run through the L10 refit entry point with a split, a changed mask and an unreviewed piece."""
    from voynich_glyphs.config import Config

    cfg = Config({"paths": {"processed": str(tmp_path)}, "glyphs": {
        "readers": [], "qa": {"baseline_method": None, "iou_threshold": 0.9}, "axis": {"min_elongation": 1.5}, "baseline": {"min_component_px": 20,
        "projection": {"smooth_px": 1, "valley_ratio": 0.3, "min_width_px": 4}}},
        "project": {"layer_versions": {"l6": "test"}}}, tmp_path / "pipeline.yaml", tmp_path)
    boxes = [Box("a", 0, 0, 10, 10), Box("b", 20, 0, 30, 10)]
    pieces = [_piece("split", 8, 2, 16, 5), _piece("changed", 1, 2, 2, 2),
              _piece("new", 23, 2, 2, 2)]
    opts = {**P, "min_part_px": 1}
    pairs, _ = attach(pieces, boxes, 10, opts)
    def assignments(*args):
        parts, rows = attach(pieces, boxes, 10, opts)
        return {b.word_id: [p for p in parts if p.word_id == b.word_id] for b in boxes}, rows

    def refit(c, augment):
        for b in boxes:
            augment({"word_id": b.word_id, "folio": "f1r"}, int(b.x0), int(b.y0), np.zeros((10, 10), bool))
        return [], [], [], None

    monkeypatch.setattr(recover_run, "load_pieces", lambda *args: pieces)
    monkeypatch.setattr(recover_run, "attach_all", assignments)
    monkeypatch.setattr(recover_run, "pruned_edges", lambda *args: [])
    monkeypatch.setattr(recover_run.glyphs_run, "run", refit)
    rc = {"layer_version": "test", "attachment_review": {"enabled": False, "table": "checks.parquet"}}
    original = recover_run.run(cfg, rc, tmp_path)
    assert original["attachment_review"] is None
    assert all(not r["rejected_word_ids"] for r in original["attachments"])

    rows = []
    for p in pairs:
        if p.cand_id == "new":
            continue
        rows.append({"folio": "f1r", "word_id": p.word_id, "cand_id": p.cand_id,
                     "decision": "reject" if p.word_id == "a" else "keep",
                     "votes": ["drawing" if p.word_id == "a" else "word_ink"] * 3,
                     "part_hash": "old" if p.cand_id == "changed" else part_hash(p),
                     "config_hash": cfg.hash, "labels_config_hash": "label-config"})
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "checks.parquet")
    rc["attachment_review"]["enabled"] = True
    reviewed = recover_run.run(cfg, rc, tmp_path)
    assert reviewed["attachment_review"]["rejected_parts"] == 1
    assert reviewed["attachment_review"]["stale_rejections"] == 1
    assert reviewed["attachments"][0]["rejected_word_ids"] == ["a"]
    assert reviewed["attachments"][0]["word_ids"] == ["a", "b"]
    assert all(not r["rejected_word_ids"] for r in reviewed["attachments"][1:])
    assert reviewed["recovered"]["a"][2].sum() == pieces[1].mask.sum()
    assert reviewed["recovered"]["b"][2].sum() == original["recovered"]["b"][2].sum()
    assert [r["word_id"] for r in reviewed["excluded_pieces"]] == ["a"]
    assert reviewed["writing_pixels"]["reader"] == 0  # stub refit produced no reader units
    counts = reviewed["writing_pixels"]
    assert counts["candidates"] == counts["free"] + counts["excluded_drawing"]
