import pytest
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from voynich_glyphs.config import Config
from voynich_glyphs.labels import audit
from voynich_glyphs.labels.audit import sample_checks


def test_audit_samples_original_rejections_without_replacement_independent_of_row_order():
    rows = [dict(folio="f", cand_id=str(i), word_id="w", decision="reject", verdict=reason)
            for reason in ("drawing", "other") for i in range(9)]
    rows.append(dict(folio="f", cand_id="kept", word_id="w", decision="keep", verdict="other"))
    counts = {"drawing": 4, "other": 6}
    selected = sample_checks(rows, counts, 42)
    assert selected == sample_checks(rows[::-1], counts, 42)
    for reason, n in counts.items():
        subset = [r for r in selected if r["verdict"] == reason]
        assert len(subset) == len({r["cand_id"] for r in subset}) == n
        assert all(r["decision"] == "reject" for r in subset)
    with pytest.raises(ValueError, match="only 9"):
        sample_checks(rows, {"other": 10}, 42)


def test_complete_contact_sheet_contains_all_sampled_pairs(tmp_path, monkeypatch):
    cfg = Config({"paths": {"processed": str(tmp_path)}}, tmp_path / "cfg", tmp_path)
    labels = Config.load("configs/labels.yaml")
    spec = Config.load("configs/attachment_audit.yaml")
    spec.data.update(sample={"other": 4}, views={"sample": 2})
    spec["sheet"].update(sheet_columns=1, sheet_rows=2, overview_columns=2)
    checks = [dict(folio="f", cand_id=str(i), word_id="w", decision="reject", verdict="other", part_hash=str(i),
                   config_hash=cfg.hash, labels_config_hash=labels.hash) for i in range(4)]
    (tmp_path / "l11").mkdir()
    pq.write_table(pa.Table.from_pylist(checks), tmp_path / "l11/attachment_checks.parquet")
    monkeypatch.setattr(audit.attachments, "load_attachments", lambda *_: checks)
    monkeypatch.setattr(audit, "_crops", lambda *_: {audit._key(r): Image.new("RGB", (10, 10)) for r in checks})
    directory = audit.make_audit(cfg, labels, spec)
    assert len(list(directory.glob("sample-*.jpg"))) == 2
    with Image.open(directory / "overview-001.jpg") as sheet:
        assert sheet.size == (2 * spec["sheet"]["cell_width_px"], 2 * spec["sheet"]["cell_height_px"])
