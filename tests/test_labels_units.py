"""L11 reference selection, held-out planting and crop geometry."""

import numpy as np
import pyarrow as pa
from PIL import Image

from voynich_glyphs import rle
from voynich_glyphs.labels.units import agreed_positions, reference_sheet, select_examples, unit_crop


def test_agreement_requires_full_code_and_same_three_positions():
    def pair(word, a, b, pos_a, pos_b, same=True, b_label="A1"):
        return dict(word_id=word, method_a=a, method_b=b, position_a=pos_a, position_b=pos_b,
                    label_a="A1", label_b=b_label, same_member=same, geometry_agree=True)
    rows = []
    for case in ["agree", "family_only", "third_reader_elsewhere"]:
        rows += [pair(case, "ZL", "RF", 1, 2), pair(case, "GC", "RF", 3, 2)]
    rows += [pair("agree", "ZL", "GC", 1, 3),
             pair("family_only", "ZL", "GC", 1, 3, False, "A2"),
             pair("third_reader_elsewhere", "ZL", "GC", 1, 4)]
    agreed = agreed_positions(pa.Table.from_pylist(rows), ["ZL", "GC", "RF"], "RF")
    assert agreed.to_pylist() == [dict(word_id="agree", label="A1", position=2)]


def test_sampling_is_disjoint_stratified_and_independent_of_row_order():
    def row(label, i):
        return dict(label=label, unit_id=f"{label}-{i}", folio=f"f{i % 2 + 1}r",
                    x_min=20, y_min=30, x_max=26, y_max=36, area=25, cost=1.0)
    pool = [row(label, i) for label, count in [("A1", 10), ("J1", 2), ("F1", 1)] for i in range(count)]
    p = dict(exemplars_per_class=2, plants_per_class=3, seed=10)
    refs, plants = select_examples(pool, p)
    assert select_examples(pool[::-1], p) == (refs, plants)
    assert len({r["folio"] for r in refs if r["label"] == "A1"}) == 2
    assert {r["unit_id"] for r in refs}.isdisjoint(r["unit_id"] for r in plants)
    assert [r["label"] for r in refs] == ["A1", "A1", "F1", "J1"]
    assert [r["label"] for r in plants] == ["A1", "A1", "A1", "J1"]


def test_crop_keeps_s1_frame_and_same_appearance_for_calibration():
    # Pixel at the edge of S1, region differs from both its actual ink box and the crop.
    mask = np.array([[False, True, False], [False, True, False]])
    r = dict(unit_id="q", x_min=1, x_max=2, y_min=3, y_max=5,
             region_x0=0, region_y0=3, region_w=3, region_h=2, rle=rle.encode(mask))
    rgb = np.full((8, 8, 3), 150, dtype=np.uint8)
    rgb[3:5, 1] = 45
    lc = {"units": dict(reference_tile_px=8, query_tile_px=8, query_pad_px=5, reference_pad_px=5,
                        outline_gap_px=0, outline_width_px=1, outline_rgb=[255, 0, 255])}
    crop = lambda origin: np.array(unit_crop(dict(r, origin=origin), rgb, lc))
    # With pad=5 the crop covers 7 x 8 S1 pixels; horizontal centring leaves 1 px of white on the right.
    query = crop("free")
    assert np.array_equal(query, crop("planted"))
    assert np.all(query[3:5, 1] == 45)
    assert np.array_equal(query[4, 2], [255, 0, 255])
    assert np.all(query[6, 2] == 150)
    reference = crop("reference")
    assert np.all(reference[3:5, 1] == 45)
    assert np.all(reference[4, 2] == 255)


def test_reference_sheet_places_each_exemplar_once():
    lc = {"units": dict(exemplars_per_class=2, reference_tile_px=10, reference_label_px=8,
                        reference_columns=2)}
    refs = [dict(unit_id=uid, label=label, eva=eva)
            for uid, label, eva in [("1", "B1", "d"), ("2", "A1", "o"), ("3", "A1", "o")]]
    colors = {"1": (0, 50, 0), "2": (0, 100, 0), "3": (0, 200, 0)}
    crops = {uid: Image.new("RGB", (10, 10), col) for uid, col in colors.items()}
    sheet = np.array(reference_sheet(refs, crops, lc))
    for col in colors.values():
        assert np.all(sheet == col, axis=2).sum() == 100
