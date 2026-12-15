"""Reviewed L10 preserves the source pixels through the ordinary Parquet output schemas."""

from pathlib import Path

import numpy as np

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.recover.attach import Part, Piece, part_hash
from voynich_glyphs.recover.pixels import remove_from_word, reviewed_pieces
from voynich_glyphs.recover.review import RoutedPart
from voynich_glyphs.recover.run import free_units
from voynich_glyphs.schema import load_schema, to_table


def test_partial_split_archive_number_merge_and_uncovered_pixels():
    # Five parts of the same piece. A different member of a merged reader word owns the
    # only reader unit, which covers half of the two assignments that reached words.
    piece = Piece("p", "folio", 10, 20, np.ones((1, 10), bool))
    unattached = Piece("q", "folio", 1, 3, np.array([[True, False, True]]))
    routes = []
    destinations = [("kept", "w0", "word_ink"), ("reassigned", "w0", "other"),
                    ("free", None, "unsure"), ("folio_number", None, "folio_number"),
                    ("excluded_drawing", None, "drawing")]
    for i, (route, dest, reason) in enumerate(destinations):
        p = Part(f"w{i}", "p", 10 + 2*i, 20, np.ones((1, 2), bool))
        routes.append(RoutedPart(p, "folio", part_hash(p), reason, [reason]*3, None, route, dest))

    unit = {"method": "RF", "folio": "folio", "word_id": "merge_member", "region_x0": 9, "region_y0": 20,
            "region_w": 4, "region_h": 1, "x_min": 11, "x_max": 13, "y_min": 20, "y_max": 21,
            "rle": [2, 2]}
    cfg = Config.load("configs/pilot.yaml")
    rc = Config.load("configs/recover_reviewed.yaml").data
    normal, numbers, records, excluded, counts = reviewed_pieces(
        [piece, unattached], routes, [unit, {**unit, "method": "ZL"}], cfg["glyphs"]["readers"],
        {"config_hash": cfg.hash, "recover_config_hash": "test", "layer_version": rc["layer_version"]})
    assert counts == {"candidates": 12, "reader": 2, "reader_residual": 2, "free": 6,
                      "initially_unattached": 2, "folio_number": 2, "excluded_drawing": 2}
    assert [r["reader_px"] for r in records] == [1, 1, 0, 0, 0]
    assert [r["free_px"] for r in records] == [1, 1, 2, 0, 0]
    archived, = excluded
    mask = rle.decode(archived["rle"], (archived["region_h"], archived["region_w"]))
    assert archived["votes"] == ["drawing"]*3 and archived["reason"] == "drawing"
    assert np.array_equal(mask, routes[-1].part.mask)
    assert (archived["region_x0"], archived["region_y0"]) == (18, 20)
    free = free_units(cfg, rc, normal, lossless=True) + free_units(cfg, rc, numbers, lossless=True, folio_numbers=True)
    by_method = {}
    for u in free:
        ys, xs = np.nonzero(rle.decode(u["rle"], (u["region_h"], u["region_w"])))
        by_method.setdefault(u["method"], []).extend(zip(xs + u["region_x0"], ys + u["region_y0"]))
    for method in ("cc", "cc_projection"):
        assert sorted(by_method[method]) == [(1, 3), (3, 3), (10, 20), (13, 20), (14, 20), (15, 20)]
    assert by_method["folio_number"] == [(16, 20), (17, 20)]
    assert len({u["unit_id"] for u in free}) == len(free)
    for name, rows in [("attachment_routes.v1", records), ("excluded_pieces.v1", excluded), ("free_units.v2", free)]:
        schema, _ = load_schema(Path("schemas") / f"l10_{name}.json")
        to_table(rows, schema)


def test_removing_archived_ink_inside_original_mask_clips_in_s1():
    p = Part("w", "p", 10, 21, np.array([[True, False, True]]))
    word = np.ones((2, 2), bool)
    assert remove_from_word(word, 11, 20, [p])
    assert word.tolist() == [[True, True], [True, False]]
    assert not remove_from_word(word, 11, 20, [p])


def test_changed_word_without_reader_retains_only_uncovered_ordinary_components():
    from voynich_glyphs.recover.pixels import retain_word_ink

    cfg = Config.load("configs/pilot.yaml")
    rc = Config.load("configs/recover_reviewed.yaml").data
    ordinary = {"folio": [Part("w", "", 101, 100, np.array([[True, False, True, True]]))]}
    # A neighbouring baseline already covers the first two occupied pixels.
    baseline = {"method": "cc", "folio": "folio", "word_id": "other", "x_min": 101.0, "x_max": 104.0,
                "y_min": 100.0, "y_max": 101.0, "region_x0": 100, "region_y0": 100, "region_w": 4,
                "region_h": 1, "rle": [1, 1, 1, 1]}
    units, words = [baseline], []
    retain_word_ink(ordinary, units, words, cfg, rc)
    assert len(units) == 2 and len(words) == 1
    u = units[-1]
    assert (u["method"], u["region_x0"], u["region_y0"], u["area"]) == ("retained_word_ink", 104, 100, 1)
    assert rle.decode(u["rle"], (1, 1)).all()
    assert words[0]["word_id"] == "w" and words[0]["n_units"] == 1
