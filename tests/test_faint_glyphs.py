"""Retries measured L4 graphs only for missing complete reader identities."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.glyphs.faint import _fit, rescue_page
from voynich_glyphs.glyphs.segment import Model, build


def _fixture(tmp_path, kind, merge=False):
    cfg = Config.load("configs/manuscript_v2_faint.yaml", root=tmp_path)
    cfg["glyphs"]["readers"] = ["RF"]
    cfg["faint"]["variants"] = [dict(threshold=0.5, pruned=True), dict(threshold=0.3, pruned=True)]
    cfg["faint"].pop("registered_box", None)
    a = dict(word_id="w", folio="f", line_id="f.1", order_in_line=0,
             locus_type="P0", rf_alignment=kind, rf_locus_id="f.1", rf_word_indices=[0],
             box_index=0, box_x=0, box_y=0, box_w=40, box_h=20, x=0, y=0, w=40, h=20,
             polygon_x=[0, 40, 40, 0], polygon_y=[0, 0, 20, 20])
    if kind == "split":
        a["rf_word_indices"] = [0, 1]
    words = [a]
    if merge:
        words = [dict(a, box_w=20, w=20, polygon_x=[0, 20, 20, 0]),
                 dict(a, word_id="v", box_index=1, order_in_line=1, box_x=20, x=20, box_w=20,
                      w=20, polygon_x=[20, 40, 40, 20])]
    masks, edges = [], []
    for w in words:
        x0 = w["x"]
        for thr in [0.5, 0.3]:
            mask = np.zeros((20, w["w"]), bool)
            for x in [6, 24]:
                if not x0 <= x < x0 + w["w"] or x == 24 and thr == 0.5:
                    continue
                mask[3:17, x - x0:x - x0 + 10] = True
                edges.append(dict(folio="f", word_id=w["word_id"], threshold=thr, source="S1", pruned=True,
                                  edge_id=f"{x}-{thr}", node_a=f"a{x}", node_b=f"b{x}",
                                  path_x=[x + 5.5] * 2, path_y=[3.5, 16.5]))
            masks.append(dict(folio="f", word_id=w["word_id"], source="S1", x0=x0, y0=0,
                              w=w["w"], h=20, threshold=thr, rle=rle.encode(mask)))
    for path, name, rows in [("words", "words", words), ("ink", "masks", masks), ("strokes", "edges", edges)]:
        folder = cfg.path_of(path)
        folder.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(rows), folder / f"{name}.parquet")

    trans = {("RF", "f.1", 0): {"sta_glyphs": ["A1", "A1"]}}
    if kind == "split":
        trans = {("RF", "f.1", i): {"sta_glyphs": ["A1"]} for i in [0, 1]}
    model = Model({"A": 1.0}, 0.5, 1.0, 1.0, 0, {})
    return cfg, trans, model


def test_retry_keeps_real_edges_masks_and_provenance(tmp_path):
    cfg, trans, model = _fixture(tmp_path, "1:1")
    out, words, audit = rescue_page(cfg, cfg, "f", set(trans), trans, model)
    assert [r["edge_ids"] for r in out] == [["6-0.3"], ["24-0.3"]]
    assert all(r["config_hash"] == cfg.hash and r["threshold"] == 0.3 for r in out + words)
    assert all(r["area"] == 140 and rle.area(r["rle"]) == 140 for r in out)
    assert [w["n_units"] for w in words] == [2]
    assert [a["reason"] for a in audit] == ["accepted"]
    assert rescue_page(cfg, cfg, "f", set(), trans, model) == ([], [], [])


def test_partial_split_cannot_duplicate_covered_reader_word(tmp_path):
    cfg, trans, model = _fixture(tmp_path, "split")
    units, words, audit = rescue_page(cfg, cfg, "f", {("RF", "f.1", 1)}, trans, model)
    assert units == words == []
    assert audit[0]["reason"] == "partial_sequence"


def test_merge_keeps_one_shared_sequence_and_correct_member_boxes(tmp_path):
    cfg, trans, model = _fixture(tmp_path, "merge", merge=True)
    units, words, _ = rescue_page(cfg, cfg, "f", set(trans), trans, model)
    assert [(u["word_id"], u["position"], u["reader_word_index"]) for u in units] == [("w", 0, 0), ("v", 1, 0)]
    assert [(w["word_id"], w["alignment_kind"], w["n_units"]) for w in words] == [
        ("w", "merge", 1), ("v", "merge", 1)]


def test_reject_mask_with_two_edges_only_in_corner_of_large_box():
    cfg = Config.load("configs/manuscript_v2_faint.yaml")
    mask = np.zeros((40, 100), bool)
    mask[2:12, 1:9] = mask[2:12, 13:21] = True
    edges = [dict(edge_id=str(x), path_x=[x + .5, x + .5], path_y=[2.5, 11.5]) for x in [5, 17]]
    graph = build("w", 0, 0, mask, edges)
    model = Model({}, 0.5, 1, 1, 0, {})
    w = dict(box_x=0, box_y=0, box_w=100, box_h=40)
    reason, result = _fit(graph, ["A1", "A1"], [w], model, cfg["glyphs"], cfg["faint"], 40)
    assert (reason, result) == ("box_span", None)


def test_reject_one_glyph_built_from_equal_fragments_on_two_rows():
    cfg = Config.load("configs/manuscript_v2_faint.yaml")
    mask = np.zeros((34, 20), bool)
    mask[1:12, 2:17] = mask[22:33, 2:17] = True
    edges = [dict(edge_id=str(y), path_x=[2.5, 16.5], path_y=[y + .5, y + .5]) for y in [6, 27]]
    graph = build("w", 0, 0, mask, edges)
    model = Model({}, 0.5, 1, 1, 0, {})
    w = dict(box_x=0, box_y=0, box_w=20, box_h=34)
    reason, result = _fit(graph, ["A1"], [w], model, cfg["glyphs"], cfg["faint"], 34)
    assert (reason, result) == ("fragmented_unit", None)


def test_reject_two_nearby_lines_and_separate_word_groups():
    cfg = Config.load("configs/manuscript_v2_faint.yaml")
    model = Model({}, 0.5, 1, 1, 0, {})
    w = dict(box_x=0, box_y=0, box_w=55, box_h=40)
    for boxes, reason in [
        ([(1, 1, 25, 10), (28, 27, 24, 10)], "off_line_unit"),
        ([(1, 12, 12, 16), (39, 12, 12, 16)], "between_words"),
    ]:
        mask = np.zeros((40, 55), bool)
        edges = []
        for x, y, width, height in boxes:
            mask[y:y + height, x:x + width] = True
            edges.append(dict(edge_id=str(x), path_x=[x + .5, x + width - .5], path_y=[y + 3.5] * 2))
        graph = build("w", 0, 0, mask, edges)
        assert _fit(graph, ["A1", "A1"], [w], model, cfg["glyphs"], cfg["faint"], 40) == (reason, None)


def test_native_fallback_uses_current_masks_and_writes_only_accepted_proposals(tmp_path):
    from voynich_glyphs.glyphs.faint_native import apply_faint

    cfg, trans, model = _fixture(tmp_path, "split")
    cfg.data["pilot"] = [dict(folio="f")]
    cfg["paths"]["schemas"] = str(Config.load("configs/pilot.yaml").path_of("schemas"))
    path = cfg.path_of("words") / "words.parquet"
    box, = pq.read_table(path).to_pylist()
    pq.write_table(pa.Table.from_pylist([dict(box, config_hash=cfg.hash)]), path)
    tdir = cfg.path_of("transcriptions")
    tdir.mkdir(parents=True)
    rows = [dict(reader=rd, locus_id=lid, word_index=i, eva_first="o", **r) for (rd, lid, i), r in trans.items()]
    pq.write_table(pa.Table.from_pylist(rows), tdir / "words.parquet")
    words = [dict(word_id="w", method="RF", status="too_few_edges", n_units=0)]
    units = []
    ids, counts = apply_faint(cfg, units, words, model)
    assert counts == dict(eligible_reader_words=2, rescued_reader_words=2, added_reader_units=2)
    assert {u["unit_id"] for u in units} == ids
    assert [u["reader_word_index"] for u in units] == [0, 1]
    proposal = cfg.path_of("glyphs") / "faint"
    assert pq.read_table(proposal / "units.parquet").to_pylist() == units
    assert pq.read_table(proposal / "words.parquet").to_pylist() == words
    assert words[0]["status"].startswith("aligned_faint_")


def test_native_reader_gap_is_blocked_by_success_on_another_frame(tmp_path):
    from voynich_glyphs.glyphs.faint_native import reader_gaps

    cfg, _, _ = _fixture(tmp_path, "1:1")
    path = cfg.path_of("words") / "words.parquet"
    box, = pq.read_table(path).to_pylist()
    box["config_hash"] = cfg.hash
    alias = dict(box, folio="left_scan", word_id="left_word")
    pq.write_table(pa.Table.from_pylist([box, alias]), path)
    successful = [dict(word_id="left_word", method="RF", n_units=1, status="aligned")]
    by_page, _ = reader_gaps(cfg, successful)
    assert not any(by_page.values())
