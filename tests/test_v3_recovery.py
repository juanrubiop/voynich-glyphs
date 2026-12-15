import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.prepare_v3_recovery import prepare
from voynich_glyphs.config import Config
from voynich_glyphs.sources.http import sha256_file


def test_v3_uses_the_fill_assembly_and_reviewed_faint_thresholds():
    v3 = Config.load("configs/manuscript_v3.yaml")
    fill = Config.load("configs/manuscript_v2_fill.yaml")
    faint = Config.load("configs/manuscript_v2_faint.yaml")
    assert v3["registration"] == fill["registration"]
    assert v3["words"] == fill["words"]
    assert "model_fill" in v3["registration"]["assembly"]["additional_box_sources"]
    assert all(faint["faint"][key] == value for key, value in v3["faint"].items())
    assert {"variants", "registered_box", "line_initial_anchor", "review_rejections"} <= v3["faint"].keys()
    assert "source_config" not in v3["faint"]
    assert faint.hash == "f4a82439f7baa788"  # pragma: allowlist secret


def test_prepare_uses_only_selected_pinned_l9_frames_and_build_local_review(tmp_path):
    cfg = Config.load("configs/manuscript_v3.yaml")
    src, out = tmp_path / "source", tmp_path / "output"
    src.mkdir()
    run = dict(pages=["a", "b"], config_hash="old", coverage_config_hash="coverage", model="model")
    (src / "run.json").write_text(json.dumps(run))
    rows = [dict(folio=f, s1_image_id=i, config_hash="old", coverage_config_hash="coverage")
            for f, i in [("a", "100"), ("b", "200")]]
    pq.write_table(pa.Table.from_pylist(rows), src / "candidates.parquet")
    pins = {f.name: sha256_file(f) for f in src.iterdir()}
    data = dict(cfg.data, paths=dict(cfg["paths"], processed=str(out), interim=str(out / "interim")),
                pilot=[dict(folio="b", s1_image_id="200")],
                build=dict(cfg["build"], l9_snapshot=dict(directory=str(src), sha256=pins)))
    cfg = Config(data, cfg.path, cfg.root)

    prepare(cfg, True)
    assert pq.read_table(out / "l9/candidates.parquet").to_pylist() == [rows[1]]
    snapshot = json.loads((out / "l9/run.json").read_text())
    assert snapshot["pages"] == ["b"] and snapshot["source"]["sha256"] == pins
    assert snapshot["config_hash"] == "old" and snapshot["selected_for_config_hash"] == cfg.hash
    labels = Config.load(out / "interim/cache_only/labels_reviewed.yaml")
    assert labels["model"]["max_workers"] == 2 and labels["model"]["backend"] == "codex_exec"
    assert labels.path_of("cache") == out / "label_cache"
    assert labels["l10_dir"] == "l10_reviewed"
    reviewed = Config.load(out / "interim/cache_only/recover_reviewed.yaml")
    assert reviewed["attachment_review"]["table"] == "l11/cache_only/attachment_checks.parquet"

    comparison = Config.load(out / "interim/cache_only/comparison_l10.yaml")
    assert [r["labels"] for r in comparison["recoveries"]] == ["l11/cache_only", "l11_reviewed/cache_only"]

    cfg["pilot"][0]["s1_image_id"] = "changed"
    with pytest.raises(ValueError, match="different S1 canvas"):
        prepare(cfg, True)
    (src / "candidates.parquet").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 differs"):
        prepare(cfg, True)
    assert pq.read_table(out / "l9/candidates.parquet").to_pylist() == [rows[1]]
