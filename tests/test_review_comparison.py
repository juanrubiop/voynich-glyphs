import json
from collections import Counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voynich_glyphs.config import Config
from voynich_glyphs.recover.comparison import DifferentBaseline, compare


def mask(x, method, width=1):
    return dict(folio="f", region_x0=x, region_y0=2, region_w=width, region_h=1,
                rle=[0, width], method=method, word_id="w", recovered_px=width)


def save_rows(path, rows):
    pq.write_table(pa.Table.from_pylist(rows), path)


def test_compare_saved_masks_counts_geometry_once_and_verifies_each_coordinate(tmp_path):
    cfg = Config({"glyphs": {"readers": ["RF", "GC"]}}, tmp_path / "cfg.yaml", tmp_path)
    rc = {"pieces": {"origins": ["pointed"], "verdicts": ["writing"]}}
    old, new, l9 = (tmp_path / name for name in ("l10", "l10_reviewed", "l9"))
    l9.mkdir()
    save_rows(l9 / "candidates.parquet", [dict(folio="f", cand_id="p", x0=0, x1=5, y0=2, y1=3,
                                               rle=[0, 5], origin="pointed", verdict="writing")])
    for directory in (old, new):
        directory.mkdir()
        (directory / "run.json").write_text(json.dumps(dict(config_hash=cfg.hash, l9_dir="l9",
                                                             l9_coverage_config_hash="same")))
        save_rows(directory / "attachments.parquet", [dict(folio="f", cand_id="p", n_px=5, word_ids=["w"])])
        save_rows(directory / "words.parquet", [dict(word_id="w", recovered_px=2)] * 2)
    # The old ink includes the pixel later archived as a drawing. Two readers overlap.
    save_rows(old / "units.parquet", [mask(0, "RF", 3), mask(1, "GC", 2)])
    save_rows(old / "free_units.parquet", [mask(3, "cc_projection")])
    save_rows(new / "units.parquet", [mask(1, "GC"), mask(1, "RF"), mask(3, "cc")])
    save_rows(new / "free_units.parquet", [mask(2, "cc_projection", 2), mask(4, "folio_number")])
    save_rows(new / "excluded_pieces.parquet", [mask(0, "drawing")])
    before, after = compare(cfg, rc, old, new)
    assert before == Counter(source=5, reader=3, new_reader=3, units=4, eligible_units=3, words=1, free_units=1)
    assert after == Counter(source=5, reader=1, new_reader=1, units=4, eligible_units=4, drawing=1, words=1, free_units=1,
                            folio_units=1)
    save_rows(new / "units.parquet", [mask(1, "GC"), mask(0, "cc")])
    with pytest.raises(ValueError, match="archived drawing appears in a glyph hypothesis"):
        compare(cfg, rc, old, new)
    save_rows(new / "units.parquet", [mask(1, "GC")])
    # Keep the area totals identical while moving one of the free pixels onto the archive.
    save_rows(new / "free_units.parquet", [mask(0, "cc_projection"), mask(2, "cc_projection"), mask(4, "folio_number")])
    with pytest.raises(ValueError, match="fail pixel conservation"):
        compare(cfg, rc, old, new)
    save_rows(old / "attachments.parquet", [dict(folio="f", cand_id="older", n_px=5, word_ids=["w"])])
    with pytest.raises(DifferentBaseline, match="different config, L9 snapshot or set of word proposals"):
        compare(cfg, rc, old, new)
