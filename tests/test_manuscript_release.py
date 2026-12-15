"""Release-only policy, S1 selection and provenance checks."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from voynich_glyphs.config import Config, REPO_ROOT
from voynich_glyphs.release import package
from voynich_glyphs.release.manuscript import StaleOutputs, _copy_table, profile_for
from voynich_glyphs.schema import load_schema


def test_v3_profile_leaves_pipeline_hash_and_pilot_inventory_intact():
    cfg = Config.load(REPO_ROOT / "configs/manuscript_v3.yaml")
    profile = profile_for(cfg)
    assert cfg.hash != profile.hash
    assert cfg.hash == "daba06a840008e11"  # pragma: allowlist secret
    assert set(package.layer_paths(cfg)) == {
        "l0", "transcriptions", "l1", "l2", "l3", "l4", "l5", "l6",
        "l9", "l10", "l11", "l10_reviewed", "l11_reviewed",
    }
    assert "attachment_checks" in profile["layers"]["l11"]
    assert "attachment_routes" in profile["layers"]["l10_reviewed"]
    assert "suggestions" in profile["layers"]["l11_reviewed"]
    pilot = Config.load(REPO_ROOT / "configs/pilot.yaml")
    assert profile_for(pilot) is None
    assert "l10" not in package.layer_paths(pilot)


def test_s1_projection_preserves_schema_order_and_detects_stale_policy(tmp_path):
    keys = ("source", "id", "config_hash", "recover_config_hash")
    definition = {"name": "sample", "version": "1", "columns": [
        {"name": key, "type": "string", "nullable": False} for key in keys]}
    schema_path = tmp_path / "sample.v1.json"
    schema_path.write_text(json.dumps(definition))
    schema, _ = load_schema(schema_path)
    rows = [("S1", "a", "pipeline", "review"), ("band", "b", "pipeline", "review"), ("S1", "c", "pipeline", "review")]
    src, dst = tmp_path / "input.parquet", tmp_path / "output" / "sample.parquet"
    expected = {"config_hash": "pipeline", "recover_config_hash": "review"}
    table = pa.Table.from_pylist([dict(zip(keys, row, strict=True)) for row in rows], schema=schema)
    pq.write_table(table, src, row_group_size=1)
    info = _copy_table(src, dst, tmp_path, expected, "S1")
    assert info == {"schema": "schemas/sample.v1.json", "rows": 2, **expected}
    selected = pq.read_table(dst)
    assert selected.schema.equals(schema, check_metadata=True)
    assert selected["id"].to_pylist() == ["a", "c"]
    with pytest.raises(StaleOutputs, match="recover_config_hash"):
        _copy_table(src, dst, tmp_path, dict(expected, recover_config_hash="old"), "S1")
    # The reviewed L11 attachment table can legitimately contain zero rows.
    pq.write_table(table.slice(0, 0), src)
    assert _copy_table(src, dst, tmp_path, expected, None)["rows"] == 0
    assert pq.read_table(dst).schema.equals(schema, check_metadata=True)


def test_failed_release_leaves_previous_complete_package(tmp_path):
    pipeline = tmp_path / "manuscript.yaml"
    pipeline.write_text(yaml.safe_dump({"release": {"private": True}, "paths": {
        **{key: key for _, key in package.LAYER_DIRS}, "processed": "v3", "release": "release"}}))
    pipeline.with_suffix(".release.yaml").write_text(yaml.safe_dump({
        "name": "manuscript", "version": "v3", "layers": {"l9": ["candidates"]},
        "policies": {"l10": "missing-policy.yaml"}}))
    previous = tmp_path / "release/manuscript-v3"
    previous.mkdir(parents=True)
    (previous / "MANIFEST.tsv").write_text("last complete package")
    cfg = Config.load(pipeline, root=tmp_path)
    with pytest.raises(FileNotFoundError, match="missing-policy"):
        package.build(cfg)
    assert list(previous.parent.iterdir()) == [previous]
    assert (previous / "MANIFEST.tsv").read_text() == "last complete package"
