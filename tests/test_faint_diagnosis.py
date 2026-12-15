"""The visual audit must not sample a parallel reader or another box of a merge twice."""
import importlib.util
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from voynich_glyphs.config import Config

audit_path = Path(__file__).resolve().parents[1] / "scripts/faint_diagnosis.py"
spec = importlib.util.spec_from_file_location("faint_diagnosis", audit_path)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_l10_actual_reader_indices_control_sampling(tmp_path):
    for name in ("l2", "l10", "comparison"):
        (tmp_path / name).mkdir()
    box = dict(illustration="H", box_index=0, box_x=0, box_y=0, box_w=10, box_h=5, x=0, y=0, w=10, h=5,
               polygon_x=[0, 9, 9], polygon_y=[0, 0, 4], rf_locus_id="a.1", rf_alignment="split")
    # Two frames of one logical transcription. Token 1 is covered in the second.
    boxes = [dict(box, word_id="w", folio="a", rf_word_indices=[0, 1, 2]),
             dict(box, word_id="v", folio="other_canvas", rf_word_indices=[1, 2])]
    pq.write_table(pa.Table.from_pylist(boxes), tmp_path / "l2/words.parquet")
    units = [dict(word_id="v", method="RF", reader_word_index=1),
             dict(word_id="w", method="cc", reader_word_index=None)]
    pq.write_table(pa.Table.from_pylist(units), tmp_path / "l10/units.parquet")
    (tmp_path / "comparison/missing_words.csv").write_text(
        "build,config_hash,reader,locus_id,word_index,reason\n"
        "v2,hash,RF,a.1,0,too_few_edges\nv2,hash,RF,a.1,1,too_few_edges\n"
        "v2,hash,RF,a.1,2,no usable L5 graph / too_few_edges\n"
        "v2,hash,RF,a.1,3,no registered box linked to locus\nv1,old,RF,a.1,4,too_few_edges\n"
    )
    config = Config({"paths": {"processed": str(tmp_path)}, "glyphs": {"readers": ["RF"]}}, tmp_path, tmp_path)
    policy = dict(inventory_build="v2", source_hash="hash", missing_reasons=["too_few_edges", "no usable L5 graph"])
    boxes, gaps = audit.inventory(config, policy)
    assert [(r["word_index"], r["still_missing"]) for r in gaps] == [(0, True), (1, False), (2, True)]
    assert set(gaps[2]["box_ids"].split()) == {"w", "v"}
    selected = audit.sample(boxes, gaps, {"seed": 0, "per_section": 9})
    assert len(selected) == 1
    assert {r["word_index"] for _, rows in selected for r in rows} <= {0, 2}
