import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.recover import verify
from voynich_glyphs.recover.attach import Part, part_hash
from voynich_glyphs.recover.run import recover_hash


def test_verify_whole_folios_without_proposals_and_all_glyph_methods(tmp_path, monkeypatch):
    cfg = Config({"paths": {"processed": str(tmp_path)}, "pilot": [{"folio": "blank"}]}, tmp_path / "c", tmp_path)
    rc = {"comparison_dir": "before", "output_dir": "after"}
    monkeypatch.setattr(verify, "checked_pieces", lambda *args: {})
    def masks(folder, name, xs):
        path = tmp_path / folder / f"{name}.parquet"
        path.parent.mkdir(exist_ok=True)
        n = len(xs)
        pq.write_table(pa.table({"folio": pa.array(["f"] * n, pa.string()),
                                 "region_x0": pa.array(xs, pa.int64()), "region_y0": [3] * n,
                                 "region_w": [1] * n, "region_h": [1] * n,
                                 "rle": pa.array([[0, 1]] * n, pa.list_(pa.int64()))}), path)
    masks("before", "units", [10, 11, 10])
    masks("before", "free_units", [12])
    masks("after", "units", [10])
    masks("after", "free_units", [11, 12])
    masks("after", "excluded_pieces", [])
    result = verify.verify(cfg, rc)
    assert result["folios"] == 2  # includes the output-only page f and configured blank page
    assert result["failures"] == {}
    counts = result["pixels"]
    assert counts["before"] == counts["after"] == counts["ordinary_before"] == counts["before_outside_archive"] == 3

    masks("after", "free_units", [11])  # original free pixel 12 disappeared
    masks("after", "excluded_pieces", [10])  # pixel 10 still appears as a word unit
    result = verify.verify(cfg, rc)
    assert result["failures"] == {"f": {"lost": 1, "ordinary_lost": 1, "archive_in_glyphs": 1,
                                         "archive_outside_l9": 1}}
    assert result["pixels"]["before_outside_archive"] == 2


def test_restoration_checks_candidate_specific_free_masks_and_remaining_archive(tmp_path):
    cfg = Config({"paths": {"processed": str(tmp_path)}}, tmp_path / "cfg", tmp_path)
    review = {**Config.load("configs/recover_reviewed.yaml").data, "output_dir": "review"}
    mask = np.array([[True, False, True]])

    def drawing(candidate, x):
        part = Part("w", candidate, x, 3, mask)
        return dict(folio="f", cand_id=candidate, word_id="w", part_hash=part_hash(part),
                    reason="drawing", votes=["drawing"] * 3, region_x0=x, region_y0=3,
                    region_w=3, region_h=1, n_px=2, rle=rle.encode(mask))

    selected, remaining = drawing("selected", 1), drawing("remaining", 5)
    key = {k: selected[k] for k in ("folio", "cand_id", "word_id", "part_hash")}
    restore = {**review, "output_dir": "restored",
               "attachment_review": {**review["attachment_review"], "restore_drawings": [key]}}
    for config in (review, restore):
        directory = tmp_path / config["output_dir"]
        directory.mkdir()
        meta = {"config_hash": cfg.hash, "recover_config_hash": recover_hash(config)}
        (directory / "run.json").write_text(json.dumps(meta))

    def write(folder, name, rows):
        pq.write_table(pa.Table.from_pylist(rows), tmp_path / folder / f"{name}.parquet")

    route = dict(selected, reason="restored_writing", route="free", recipient=None, reader_px=0, free_px=2)
    write("review", "excluded_pieces", [selected, remaining])
    write("restored", "excluded_pieces", [remaining])
    write("restored", "attachment_routes", [route])
    left = dict(selected, region_w=1, rle=[0, 1], method="cc_projection")
    right = dict(left, region_x0=3)
    component = dict(selected, method="cc")
    write("restored", "free_units", [component, left, right])
    assert verify.verify_restorations(cfg, restore, review) == {
        "restored_parts": 1, "restored_pixels": 2, "remaining_parts": 1, "remaining_pixels": 2}

    # A whole-folio union still covers both coordinates when the second pixel belongs to a different candidate.
    write("restored", "free_units", [component, left, dict(right, cand_id="unrelated")])
    with pytest.raises(ValueError, match="this candidate's cc_projection"):
        verify.verify_restorations(cfg, restore, review)
    write("restored", "free_units", [dict(component, cand_id="unrelated"), left, right])
    with pytest.raises(ValueError, match="this candidate's cc free units"):
        verify.verify_restorations(cfg, restore, review)
    write("restored", "free_units", [component, left, right])
    write("restored", "excluded_pieces", [dict(remaining, region_x0=6)])
    with pytest.raises(ValueError, match="mask or votes changed"):
        verify.verify_restorations(cfg, restore, review)
