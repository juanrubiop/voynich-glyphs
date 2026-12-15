"""Normal L10 fits and reviewed L9 pixel routes take precedence over a native faint proposal."""

from collections import defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voynich_glyphs.config import Config
from voynich_glyphs.recover import run as recovery
from voynich_glyphs.recover.attach import Part, Piece, part_hash
from voynich_glyphs.recover.faint import compose_faint
from voynich_glyphs.recover.review import ReviewResult, RoutedPart


def test_recover_faint_merges_across_frames_and_reviewed_drawing(tmp_path, monkeypatch):
    cfg = Config.load("configs/pilot.yaml", root=tmp_path)
    cfg.data.update(faint={"missing_reasons": ["too_few_edges", "no usable L5 graph"]})
    cfg["paths"].update(words="l2", glyphs="l5", processed=".")
    cfg["glyphs"]["readers"] = ["RF"]
    chash = cfg.hash

    def write(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), path)

    # A two-box merge, a split and an independently recovered token of the split on the other scan.
    boxes = [("a", "f1", [0]), ("b", "f1", [0]), ("split", "f1", [1, 2]), ("right", "f2", [2])]
    write(tmp_path / "l2/words.parquet", [dict(word_id=wid, folio=page, config_hash=chash, rf_locus_id="line", rf_word_indices=idx)
                                         for wid, page, idx in boxes])

    def unit(wid, page, index, left):
        return dict(word_id=wid, folio=page, config_hash=chash, method="RF", position=index, reader_word_index=index,
                    unit_id=f"{wid}-{index}", rle=[0, 2], region_x0=left, region_y0=1, region_w=2, region_h=1,
                    x_min=left, x_max=left + 2, y_min=1, y_max=2)

    def word(wid, page, status, count):
        return dict(word_id=wid, folio=page, config_hash=chash, method="RF", status=status, n_units=count)

    proposals = [unit("a", "f1", 0, 10), unit("b", "f1", 0, 12),
                 unit("split", "f1", 1, 16), unit("split", "f1", 2, 18)]
    directory = tmp_path / "l5/faint"
    write(directory / "units.parquet", proposals)
    write(directory / "words.parquet", [word(wid, "f1", "aligned_faint_pruned", n)
                                        for wid, n in [("a", 1), ("b", 1), ("split", 2)]])

    # An L9 attachment supplies one of the proposed merge's four pixels.
    piece = Piece("p", "f1", 10, 1, np.ones((1, 1), bool))
    part = Part("a", "p", piece.x0, piece.y0, piece.mask)
    monkeypatch.setattr(recovery, "load_pieces", lambda *args: [piece])
    monkeypatch.setattr(recovery, "attach_all", lambda *args: (
        {"a": [part]}, [dict(folio="f1", cand_id="p", status="attached", n_px=1, word_ids=["a"])]))
    monkeypatch.setattr(recovery, "pruned_edges", lambda *args: [])

    def refit(_cfg, augment):
        augment(dict(folio="f1", word_id="a"), 10, 1, np.zeros((1, 2), bool))
        return [unit("right", "f2", 2, 40)], [word("right", "f2", "aligned", 1)], [], None

    monkeypatch.setattr(recovery.glyphs_run, "run", refit)
    rc = Config.load("configs/recover.yaml").data
    before = recovery.run(cfg, rc, None)
    assert before["faint"] == {"rescued_reader_words": 1, "added_reader_units": 2}
    assert [(u["word_id"], u["recovered_px"]) for u in before["units"]] == [("right", 0), ("a", 1), ("b", 0)]
    for name in ("units", "words"):
        assert all(r["config_hash"] == chash and r["recover_config_hash"] == recovery.recover_hash(rc)
                   for r in before[name])
        write(tmp_path / "l10" / f"{name}.parquet", before[name])

    def review(_cfg, _rc, parts, _rows, _geometry):
        parts.clear()
        route = RoutedPart(part, "f1", part_hash(part), "drawing", ["drawing"] * 3, None, "excluded_drawing")
        return ReviewResult([route], {})

    monkeypatch.setattr(recovery, "apply_reviews", review)
    reviewed = Config.load("configs/recover_reviewed.yaml").data
    after = recovery.run(cfg, reviewed, None)
    assert after["faint"] == {"rescued_reader_words": 0, "added_reader_units": 0}
    assert [(u["word_id"], u["method"], u["region_x0"], u["region_w"]) for u in after["units"]] == [
        ("right", "RF", 40, 2), ("a", "retained_word_ink", 11, 1), ("b", "retained_word_ink", 12, 2)]
    archived, = after["excluded_pieces"]
    assert (archived["region_x0"], archived["n_px"]) == (10, 1)
    assert all(r["recover_config_hash"] == recovery.recover_hash(reviewed) for r in after["units"])

    write(directory / "units.parquet", [{**p, "config_hash": "stale"} for p in proposals])
    with pytest.raises(ValueError, match="different pipeline config"):
        compose_faint(cfg, [], [], defaultdict(list), [], {})


@pytest.mark.parametrize(("variant", "claim", "accepted"), [
    ("line_initial_anchor", "foreign reader", False),
    ("line_initial_anchor", "other frame", True),
    ("line_initial_anchor", "free writing", False),
    ("line_initial_anchor", "other recipient", False),
    ("line_initial_anchor", "split piece", False),
    ("line_initial_anchor", "own part", True),
    ("registered_box", "foreign reader", True),
    ("registered_box", "free writing", True),
])
def test_anchor_rechecks_pixel_ownership(tmp_path, variant, claim, accepted):
    cfg = Config.load("configs/pilot.yaml", root=tmp_path)
    cfg.data.update(faint={"missing_reasons": ["no usable L5 graph"]})
    cfg["paths"].update(words="l2", glyphs="l5")
    cfg["glyphs"]["readers"] = ["RF"]
    cfg.path_of("words").mkdir()
    directory = cfg.path_of("glyphs") / "faint"
    directory.mkdir(parents=True)
    pair = ("initial", "RF")
    chash = cfg.hash
    word = dict(word_id="initial", folio="f1", method="RF", n_units=2, status=f"aligned_faint_{variant}",
                config_hash=chash)
    boxes = [dict(word_id=wid, folio="f1", config_hash=chash, rf_locus_id="line", rf_word_indices=[idx])
             for wid, idx in [("initial", 0), ("other", 1)]]
    pq.write_table(pa.Table.from_pylist(boxes), cfg.path_of("words") / "words.parquet")
    pq.write_table(pa.Table.from_pylist([word]), directory / "words.parquet")
    units = [dict(word_id="initial", folio="f1", method="RF", unit_id=f"u{idx}", config_hash=chash,
                  x_min=x, x_max=x+2, y_min=1, y_max=2, rle=[0, 2], region_x0=x, region_y0=1,
                  region_w=2, region_h=1) for idx, x in enumerate([8, 12])]
    pq.write_table(pa.Table.from_pylist(units), directory / "units.parquet")

    # The second sign overlaps a current reader or L9 claim. Each decision applies to both signs.
    current, pieces, by_word = [], [], {}
    if claim in {"foreign reader", "other frame"}:
        current.append({**units[1], "unit_id": "original", "word_id": "other",
                        "folio": "f2" if claim == "other frame" else "f1"})
    else:
        mask = np.array([[True, True]])
        pieces.append(Piece("p", "f1", 12, 1, mask))
        if claim == "own part":
            by_word["initial"] = [Part("initial", "p", 12, 1, mask)]
        elif claim == "other recipient":
            by_word["other"] = [Part("other", "p", 12, 1, mask)]
        elif claim == "split piece":
            by_word["initial"] = [Part("initial", "p", 12, 1, mask[:, :1])]
            by_word["other"] = [Part("other", "p", 13, 1, mask[:, 1:])]
    added, blocked, count = compose_faint(cfg, current, [], {}, pieces, by_word)
    assert added == ({"u0", "u1"} if accepted else set())
    assert blocked == (set() if accepted else {pair})
    assert count == int(accepted)
