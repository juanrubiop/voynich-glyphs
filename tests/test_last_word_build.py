import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.compare_last_words import append_units, check_units
from scripts.last_word_paint import paint_components


def test_materialized_units_keep_original_order_and_provenance(tmp_path):
    base, side = tmp_path / "old.parquet", tmp_path / "side.parquet"
    old = pa.table(
        dict(
            unit_id=["u1", "u2"],
            config_hash=["old", "old"],
            recover_config_hash=["rev", "rev"],
            recovered_px=[2, 0],
            rle=[[1, 4], [0, 2, 1]],
        )
    )
    pq.write_table(old, base, row_group_size=1)
    addition = dict(unit_id="u3", config_hash="side", rle=[2, 8], hypothesis_source="red contrast")
    assert append_units(base, side, [addition], "rev") == 2
    merged = pq.read_table(side)
    assert merged.slice(0, 2).equals(old)
    assert merged["recovered_px"].to_pylist() == [2, 0, 0]
    with pytest.raises(ValueError, match="already belongs"):
        append_units(base, side, [dict(addition, unit_id="u1")], "rev")
    assert pq.read_table(side).equals(merged)


def test_same_locus_and_index_need_the_actual_reader_link_and_mask():
    row = dict(
        word_id="w",
        folio="scan",
        method="RF",
        locus_id="f.2",
        reader_word_index=0,
        rle=[0, 1, 1],
        area=1,
        region_w=2,
        region_h=1,
        region_x0=20,
        region_y0=30,
        x_min=20,
        x_max=21,
        y_min=30,
        y_max=31,
        unit_id="a",
        config_hash="side",
        hypothesis_source="paint",
    )
    key = "RF", "f.2", 0
    args = ({key: {"folio": "f"}}, {("scan", "w", *key)}, {"scan": "f"}, "side")
    assert check_units([row], *args) == {key}
    with pytest.raises(ValueError, match="no matching"):
        check_units([dict(row, method="ZL")], *args)
    with pytest.raises(ValueError, match="invalid unit mask"):
        check_units([dict(row, rle=[0, 2])], *args)
    with pytest.raises(ValueError, match="differs from mask"):
        check_units([dict(row, x_min=19)], *args)


def test_paint_fallback_keeps_only_unclaimed_components_crossing_the_label_body():
    rgb = np.full((30, 50, 3), [160, 65, 55], dtype=np.uint8)
    rgb[:, 2:4, 0] = 60  # continuous container outline
    rgb[3:7, 9:12, 0] = 60  # fleck above the writing
    rgb[12:22, 16:19, 0] = 60
    rgb[12:22, 30:33, 0] = 60
    claimed = np.zeros(rgb.shape[:2], bool)
    claimed[16, 31] = True
    p = dict(channel=0, smooth_sigma=0.6, background_sigma=4, minimum_contrast=14, min_component_px=5)
    masks = paint_components(rgb, claimed, 17, p)
    assert len(masks) == 1
    assert masks[0][17, 17]


def test_partial_word_records_original_glyph_positions(tmp_path):
    from scripts.compare_last_words import gained_words
    from voynich_glyphs.config import Config

    source = Config({"paths": {"transcriptions": "."}}, tmp_path / "cfg", tmp_path)
    pq.write_table(
        pa.Table.from_pylist(
            [dict(reader="RF", locus_id="f.1", word_index=4, sta_glyphs=["A1", "B1", "A1", "C1"])]
        ),
        tmp_path / "words.parquet",
    )
    first = dict(
        folio="f",
        method="RF",
        locus_id="f.1",
        reader_word_index=4,
        word_id="w",
        position=1,
        label="B1",
        hypothesis_source="partial",
    )
    last = dict(first, position=3, label="C1")
    (row,) = gained_words(source, [last, first], "side")
    assert (row["sequence"], row["units"], row["expected_units"], row["positions"]) == ("partial", 2, 4, "1 3")
    with pytest.raises(ValueError, match="disagree with reader"):
        gained_words(source, [dict(first, label="A1")], "side")
