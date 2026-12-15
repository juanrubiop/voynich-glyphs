import numpy as np

from voynich_glyphs.glyphs.faint_anchor import Prediction, isolated_signs, one_sign_per_cut
from voynich_glyphs.glyphs.segment import Alignment, build


def _scene():
    prob = np.zeros((60, 110))
    for x in [25, 38, 51]:
        prob[26:34, x:x + 8] = 0.9
    pred = Prediction(23, 60, 16, 29, 0, 68)
    word = dict(box_x=47, box_w=18, box_y=19, box_h=22)
    p = dict(max_component_offset=.52, min_unclaimed_fraction=.44, component_gap_heights=.42,
             max_word_gap_heights=1.3, width_ratio=[.70, 1.35], old_box_fraction=[.10, .80],
             min_same_box_support=.6)
    return prob, pred, word, p


def test_anchor_preserves_other_owner_and_requires_existing_target_to_support_candidate():
    prob, pred, word, p = _scene()
    foreign = np.zeros_like(prob, bool)
    foreign[26:29, 51:59] = True
    ys, xs = np.where(prob[:, 51:59] > 0)
    own = [(xs + 51, ys, len(xs))]
    args = (prob, .5, (0, 0, 110, 60), pred, word, 3, foreign)
    mask, evidence = isolated_signs(*args, own, {"min_unit_area_px": 15}, p)
    assert not np.any(mask & foreign)
    assert evidence["unclaimed_component_areas"] == [64, 64, 40]
    assert evidence["retained_same_box_pixels"] == [40]
    assert isolated_signs(*args, [(xs, ys, len(xs))], {"min_unit_area_px": 15}, p) is None


def test_anchor_rejects_an_extra_word_cluster_or_missing_sign():
    prob, pred, word, p = _scene()
    foreign = np.zeros_like(prob, bool)
    args = (.5, (0, 0, 110, 60), pred, word, 3, foreign, [], {"min_unit_area_px": 15}, p)
    assert isolated_signs(prob, *args) is not None
    prob[26:34, 3:11] = .9
    assert isolated_signs(prob, *args) is None
    prob[:, :38] = 0
    assert isolated_signs(prob, *args) is None


def test_anchored_cuts_must_cover_individual_components():
    mask = np.zeros((12, 30), bool)
    mask[2:10, 4:13] = mask[2:10, 21:28] = True
    edges = [dict(edge_id=str(x), path_x=[x+.5, x+.5], path_y=[2.5, 9.5]) for x in [5, 11, 24]]
    graph = build("w", 0, 0, mask, edges)
    assert one_sign_per_cut(graph, Alignment([0, 2, 3], [], 0, []))
    assert not one_sign_per_cut(graph, Alignment([0, 1, 3], [], 0, []))


def test_reader_predictions_must_agree_in_absolute_coordinates():
    from voynich_glyphs.glyphs.faint_anchor import _agree_on_group
    mask = np.array([[True, True], [False, True]])
    rf = ((7, 9, mask), None, {})
    zl = ((6, 8, np.pad(mask, 1)), None, {})
    assert _agree_on_group({"RF": rf, "ZL": zl})
    assert not _agree_on_group({"RF": rf, "ZL": ((7, 8, mask), None, {})})
    assert not _agree_on_group({})


def test_distinct_anchored_boxes_cannot_share_even_one_pixel():
    from voynich_glyphs.glyphs.faint_anchor import _disjoint_boxes
    mask = np.ones((3, 5), bool)
    def candidate(x, y):
        return (x, y, mask, []), {}
    proposals = {"a": candidate(2, 4), "b": candidate(6, 6), "c": candidate(8, 1)}
    assert list(_disjoint_boxes(proposals)) == ["c"]


def test_reader_without_following_ink_cannot_inherit_another_readers_anchors(tmp_path, monkeypatch):
    from pathlib import Path
    from types import SimpleNamespace
    import pyarrow as pa
    import pyarrow.parquet as pq
    from voynich_glyphs import rle
    from voynich_glyphs.glyphs import faint_anchor as fa

    wds = [dict(word_id=str(i), order_in_line=i, locus_type="P0", line_id="f.1",
                **{f"{rd}_{field}": value for rd in ("rf", "zl") for field, value in [
                    ("alignment", "1:1"), ("locus_id", "f.1"), ("word_indices", [i])]}) for i in range(4)]
    tile = np.ones((5, 6), bool)
    rows = [dict(word_id=str(i), method="RF", reader_word_index=i, region_x0=i*15, region_y0=30,
                 region_w=6, region_h=5, rle=rle.encode(tile), x_min=i*15, x_max=i*15+6,
                 y_min=30, y_max=35) for i in range(1, 4)]
    folder = Path(tmp_path, "l10")
    folder.mkdir()
    t = pa.Table.from_pylist([dict(r, folio="f") for r in rows])
    pq.write_table(t, folder / "units.parquet")
    pq.write_table(t.slice(0, 0), folder / "free_units.parquet")
    source = SimpleNamespace(path_of=lambda _: tmp_path)
    cfg = {"glyphs": {"readers": ["ZL", "RF"]}, "faint": {"line_initial_anchor": dict(
        anchor_count=3, min_signs=2, height_percentiles=[10, 90], max_slope_deg=15,
        max_line_residual=.35, search_margin_heights=2.2)}}
    monkeypatch.setattr(fa, "_page_map", lambda *args: np.ones((100, 100)))
    monkeypatch.setattr(fa, "isolated_signs", lambda *args: (tile, {}))
    monkeypatch.setattr(fa, "_edges", lambda *args, **kwargs: [])
    monkeypatch.setattr(fa, "build", lambda *args: SimpleNamespace())
    trans = {(rd, "f.1", 0): {"sta_glyphs": ["A1", "C1"]} for rd in ["RF", "ZL"]}
    proposal = fa.line_initial_graphs(cfg, source, "f", wds, set(trans), trans, [], .5)
    assert list(proposal["0"][1]) == ["RF"]
    assert proposal["0"][1]["RF"][2]["anchor_reader"] == "RF"
