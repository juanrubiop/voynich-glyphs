import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voynich_glyphs import rle
from voynich_glyphs.glyphs.faint_build import overlay_table, overlap, shared_frame_overlap
from voynich_glyphs.glyphs.faint_box import registered_region
from voynich_glyphs.wordink import Band


def test_overlay_never_replaces_aligned_word_and_preserves_existing_file(tmp_path):
    src, dest = tmp_path / "source.parquet", tmp_path / "side.parquet"
    rows = [{"word_id": "old", "method": "RF", "n_units": 2, "config_hash": "source", "folio": "f1r"},
            {"word_id": "empty", "method": "RF", "n_units": 0, "config_hash": "source", "folio": "f1r"}]
    original = pa.Table.from_pylist(rows)
    pq.write_table(original, src)
    new = dict(rows[1], n_units=3, config_hash="side")
    overlay_table(src, dest, "side", "source", None, [new], replace_pairs={("empty", "RF")})
    with pytest.raises(ValueError, match="successful alignment"):
        overlay_table(src, dest, "side", "source", None, replace_pairs={("old", "RF")})
    assert pq.read_table(dest).to_pylist() == [dict(rows[0], config_hash="side"), new]
    assert pq.read_table(src).equals(original)


def test_l10_added_pixels_use_absolute_s1_coordinates():
    unit = dict(region_x0=9, region_y0=21, region_h=2, region_w=4, rle=rle.encode(np.ones((2, 4), bool)))
    recovered = (11, 20, np.array([[1, 0, 0], [1, 1, 0], [1, 0, 0]], dtype=bool))
    assert overlap(unit, recovered) == 3
    assert overlap(unit, None) == 0


def test_registered_box_retains_word_components_and_excludes_neighbor_and_crossing_rule():
    prob = np.zeros((60, 100))
    prob[26:34, 20:24] = 1
    prob[26:34, 33:37] = 1
    prob[25:36, 45:50] = 1  # already owned by the word beside this box
    prob[:, 53:55] = 1  # continues beyond context
    word = dict(word_id="w", line_id="l", box_x=12, box_y=20, box_w=45, box_h=20, w=6)
    neighbor = dict(word_id="other", line_id="l", box_x=45, box_y=25, box_w=5, box_h=11,
                    polygon_x=[45, 50, 50, 45], polygon_y=[25, 25, 36, 36])
    params = dict(context_pad_px=5, min_component_px=5, min_inside_fraction=.6,
                  margin_height_fraction=.22, band_width_factor=1., rule_band_fraction=.85, rule_aspect=7., max_core_offset=2., min_width_gain=1.2)
    x, y, mask = registered_region(word, [neighbor], Band(30, 0, 9, 4), prob, 0.5, params)
    out = np.zeros_like(prob, dtype=bool)
    out[y:y+mask.shape[0], x:x+mask.shape[1]] = mask
    assert np.array_equal(out[:, :40], prob[:, :40] > 0)
    assert not out[:, 40:].any()


def test_registered_box_rejects_writing_on_another_line():
    prob = np.zeros((60, 90))
    prob[20:24, 20:34] = 1
    word = dict(word_id="w", line_id="l", box_x=12, box_y=18, box_w=35, box_h=28, w=6)
    params = dict(context_pad_px=5, min_component_px=5, min_inside_fraction=.6,
                  margin_height_fraction=.22, band_width_factor=1., rule_band_fraction=.85, rule_aspect=7., max_core_offset=2., min_width_gain=1.2)
    assert registered_region(word, [], Band(42, 0, 9, 4, open_above=True), prob, .5, params) is None

def test_agreement_projects_new_masks_to_same_s1_axis():
    old = dict(unit_id="old", region_x0=30, region_y0=20, region_h=2, region_w=4,
               axis_dx=0, axis_dy=1, rle=rle.encode(np.ones((2, 4), bool)))
    padded = np.zeros((5, 6), bool)
    padded[2:4, 1:5] = True
    new = dict(old, unit_id="new", region_x0=29, region_y0=18, region_h=5, region_w=6, rle=rle.encode(padded))
    compare = shared_frame_overlap({"new"})
    assert compare(new, old) == 1
    assert compare(new, dict(old, unit_id="other", region_y0=40)) == 0
