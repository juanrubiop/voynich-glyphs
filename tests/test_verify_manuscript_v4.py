import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import verify_manuscript_v4 as audit
from voynich_glyphs.config import Config


def test_v4_pixel_audit_covers_archive_and_lost_alternative(tmp_path, monkeypatch):
    cfg = Config({"pilot": [{"folio": "blank"}]}, tmp_path / "cfg", tmp_path)
    base, out = tmp_path / "v3", tmp_path / "v4"

    def masks(root, layer, name, xs):
        folder = root / layer
        folder.mkdir(parents=True, exist_ok=True)
        n = len(xs)
        # Multiple discontiguous runs for one folio, with nonzero Arrow slice offsets.
        table = pa.table(dict(folio=["p" if i % 2 == 0 else "q" for i in range(n)],
                              region_x0=xs, region_y0=[0]*n, region_w=[2]*n, region_h=[2]*n,
                              rle=pa.array([[1, 2, 1]]*n, type=pa.list_(pa.int64()))))
        pq.write_table(table, folder / f"{name}.parquet")

    for layer in audit.LAYERS:
        for folder in (base, out):
            masks(folder, layer, "units", [1, 2, 5] if folder == base else [1, 2, 5, 6])
            if layer != "l5":
                masks(folder, layer, "free_units", [8])
    for folder in (base, out):
        masks(folder, "l10_reviewed", "excluded_pieces", [11])
    from voynich_glyphs.recover.attach import Piece
    piece = Piece("candidate", "p", 11, 0, np.array([[False, True], [True, False]]))
    monkeypatch.setattr(audit, "checked_pieces", lambda *args: {"p": [piece]})
    result = audit.pixel_audit(cfg, base, out, {})
    assert result["folios"] == 3
    assert result["l5"] == {"v3": 6, "v4": 8, "lost": 0, "added": 2}
    assert result["archive"] == {"v3": 2, "v4": 2, "lost": 0, "added": 0}
    assert result["review"]["l9_missing"] == result["review"]["archive_in_glyphs"] == 0

    # Keep total area and reader coverage but move one hypothesis to a new S1 location.
    masks(out, "l5", "units", [1, 2, 15, 6])
    with pytest.raises(ValueError, match="p/l5: 2 v3 pixels lost"):
        audit.pixel_audit(cfg, base, out, {})


def test_gains_use_reader_locus_and_index():
    old = {("RF", "f1r.1", 1)}
    added = {("RF", "f1r.1", 2)}
    assert audit.check_gains(old, old | added, added)["gained"] == {"RF": 1}
    with pytest.raises(ValueError, match="Lost"):
        audit.check_gains(old, added, added)
    with pytest.raises(ValueError, match="accepted"):
        audit.check_gains(old, old | {("RF", "f1r.2", 2)}, added)


def test_gap_join_preserves_adjudication_and_final_pipeline_reason(tmp_path):
    key = dict(reader="RF", locus_id="f1r.1", word_index="1")
    source = dict(key, config_hash="side", reason="outside the box", sheet="audit/sheet.png")
    current = dict(key, build="l10_reviewed", reason="too_few_edges")
    (tmp_path / "last/audit").mkdir(parents=True)
    (tmp_path / "last/audit/sheet.png").write_bytes(b"evidence")
    result, = audit.reviewed_gaps([current], [source], "final", tmp_path / "last", tmp_path / "v4/comparison")
    assert result["config_hash"] == "final" and result["source_config_hash"] == "side"
    assert result["reason"] == "outside the box" and result["pipeline_reason"] == "too_few_edges"
    assert result["sheet"] == "evidence/audit/sheet.png"
    assert (tmp_path / "v4/comparison" / result["sheet"]).read_bytes() == b"evidence"
    with pytest.raises(ValueError, match="identities"):
        audit.reviewed_gaps([dict(current, word_index="2")], [source], "final", tmp_path, tmp_path)
    with pytest.raises(ValueError, match="outside the source audit"):
        audit.reviewed_gaps([current], [dict(source, sheet="../other")], "final", tmp_path, tmp_path)
