import hashlib

import pyarrow.parquet as pq
import pytest

from scripts.prepare_manuscript_v4 import copy_checked
from voynich_glyphs.config import Config, REPO_ROOT
from voynich_glyphs.last_word_cuts import _schema as stage_unit_schema
from voynich_glyphs.release.manuscript import StaleOutputs, _copy_supplement, profile_for
from voynich_glyphs.schema import write_parquet
from voynich_glyphs.sources.http import sha256_file


def test_snapshot_install_keeps_prior_bytes_on_digest_failure(tmp_path):
    source, dest = tmp_path / "input", tmp_path / "v4" / "output"
    source.write_bytes(b"frozen")
    digest = hashlib.sha256(b"frozen").hexdigest()
    copy_checked(source, dest, digest)
    source.write_bytes(b"other")
    with pytest.raises(ValueError, match="SHA-256"):
        copy_checked(source, dest, hashlib.sha256(b"unexpected").hexdigest())
    assert dest.read_bytes() == b"frozen"


def test_release_carries_supplement_schema_and_rejects_changed_evidence(tmp_path):
    cfg = Config({"paths": {"schemas": str(REPO_ROOT / "schemas"), "processed": "final"},
                  "composition": {"config_hashes": {"last": "source"}, "sha256": {"last": {}}}},
                 tmp_path / "cfg", tmp_path)
    supplement = dict(directory="last_words", source="last", layer_version="0.2.0",
                      tables=["cuts/units.parquet"], files=["run.json"])
    root = cfg.path_of("processed") / supplement["directory"]
    source = root / supplement["tables"][0]
    write_parquet([], stage_unit_schema(cfg), source)
    (root / "run.json").write_text("{}")
    cfg["composition"]["sha256"]["last"].update({str(p.relative_to(root)): sha256_file(p)
                                               for p in (source, root / "run.json")})
    package = tmp_path / "package"
    package.mkdir()
    tables = {}
    _copy_supplement(cfg, supplement, package, tables)
    file, info = next(iter(tables.items()))
    assert info["schema"] == "schemas/last_word_units.v1.json"
    assert (package / info["schema"]).is_file() and pq.read_schema(package / file).equals(stage_unit_schema(cfg))
    (root / "run.json").write_text("stale")
    with pytest.raises(StaleOutputs):
        _copy_supplement(cfg, supplement, package, {})


def test_v4_profile_resolves_all_source_generations_and_keeps_two_label_workers():
    cfg = Config.load(REPO_ROOT / "configs/manuscript_v4.yaml")
    profile = profile_for(cfg)
    assert profile["version"] == "v4" and cfg["release"]["private"]
    for key, file in cfg["composition"]["sources"].items():
        assert Config.load(REPO_ROOT / file).hash == cfg["composition"]["config_hashes"][key]
    assert cfg["build"]["labels"] == {"backend": "codex_exec", "max_workers": 2}
    assert cfg.path_of("release").parent == cfg.path_of("processed")
    assert set(profile["supplement"]["tables"]) <= cfg["composition"]["sha256"]["last"].keys()
