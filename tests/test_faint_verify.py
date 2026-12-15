import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.faint_verify import check_records


def test_preservation_keys_and_full_unit_masks(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    rows = [
        dict(unit_id=k, rle=mask, config_hash="old", cost=cost)
        for k, mask, cost in [("a", [0, 1, 3], None), ("b", [2, 1, 1], 0.7)]
    ]
    pq.write_table(pa.Table.from_pylist(rows), old / "units.parquet")
    updated = [dict(r, config_hash="new") for r in reversed(rows)] + [dict(rows[0], unit_id="c")]
    pq.write_table(pa.Table.from_pylist(updated), new / "units.parquet")
    assert check_records(old, new, "units") == (2, ["c"])
    updated[1]["rle"] = [1, 1, 2]
    pq.write_table(pa.Table.from_pylist(updated), new / "units.parquet")
    with pytest.raises(ValueError, match="rle"):
        check_records(old, new, "units")


def test_preservation_of_word_alignment_with_units(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    rows = [dict(word_id="w", method=r, status=s, n_units=n) for r, s, n in [
        ("RF", "aligned", 3), ("GC", "too_few_edges", 0), ("ZL", "aligned", 2),
    ]]
    pq.write_table(pa.Table.from_pylist(rows), old / "words.parquet")
    updated = [dict(rows[2]), dict(rows[1], status="aligned", n_units=1), dict(rows[0])]
    pq.write_table(pa.Table.from_pylist(updated), new / "words.parquet")
    assert check_records(old, new, "words") == (2, [])
    updated[0]["status"] = "too_few_edges"
    pq.write_table(pa.Table.from_pylist(updated), new / "words.parquet")
    with pytest.raises(ValueError, match="status"):
        check_records(old, new, "words")


def test_other_word_overlap_uses_S1_pixels_and_excludes_same_word_and_other_readers():
    from scripts.faint_verify import other_word_masks

    def unit(word, reader, x, rle):
        return dict(word_id=word, method=reader, x_min=x, x_max=x+3, y_min=4, y_max=5,
                    region_x0=x, region_y0=4, region_w=3, region_h=1, rle=rle)

    rescued = [unit("target", "RF", 10, [0, 3]), unit("target", "RF", 11, [0, 2, 1])]
    original = pa.Table.from_pylist([
        unit("other", "RF", 9, [0, 2, 1]), unit("other2", "RF", 8, [2, 1]),
        unit("target", "RF", 10, [0, 3]), unit("other", "ZL", 10, [0, 3]),
    ])
    x, y, added, shared = other_word_masks(rescued, original)
    assert (x, y) == (10, 4)
    assert added.tolist() == [[1, 1, 1, 0]]
    assert shared.tolist() == [[1, 0, 0, 0]]


def test_complete_gallery_starts_with_section_sample_and_uses_one_reader_per_box():
    from scripts.faint_verify import sample_words

    cfg = {"glyphs": {"readers": ["ZL", "RF"], "qa": {"sheet_method": "RF"}},
           "project": {"random_seed": 2}, "faint": {"qa": {"sample_words": 2}}}
    words = {wid: {"illustration": section} for wid, section in [("a", "H"), ("b", "S"), ("c", "H")]}
    groups = {("a", "ZL"): [], ("a", "RF"): [], ("b", "ZL"): [], ("c", "RF"): []}
    sample = sample_words(cfg, groups, words)
    all_boxes = sample_words(cfg, groups, words, all_boxes=True)
    assert all_boxes[:len(sample)] == sample
    assert {wid for wid, _ in all_boxes} == words.keys()
    assert dict(all_boxes)["a"] == "RF" and len(all_boxes) == len(words)


def test_anchor_only_boxes_append_without_displacing_a_previously_reviewed_reader():
    from scripts.faint_verify import automatic_order, sample_words

    cfg = {"glyphs": {"readers": ["ZL", "RF"], "qa": {"sheet_method": "RF"}},
           "project": {"random_seed": 2}, "faint": {"qa": {"sample_words": 2}}}
    words = {wid: {"illustration": section} for wid, section in [("a", "H"), ("b", "S"), ("c", "H")]}
    initial = {("a", "ZL"): [], ("b", "RF"): []}
    original = sample_words(cfg, initial, {k: words[k] for k in ["a", "b"]}, all_boxes=True)
    anchor = {("a", "RF"), ("c", "RF")}
    assert automatic_order(cfg, initial | dict.fromkeys(anchor, []), words, anchor) == original + [("c", "RF")]
