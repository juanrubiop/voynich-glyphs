"""Page-specific assembly, pins, and two frames sharing a transcription locus."""

import hashlib
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from voynich_glyphs.config import Config
from voynich_glyphs.registration.assembly import BOX_TABLES, S2_TABLES, assemble
from voynich_glyphs.schema import load_schema, write_parquet


SCHEMAS = Path(__file__).resolve().parents[1] / "schemas"


def source(tmp, name, folio, frame, model, index):
    path = tmp / f"{name}.yaml"
    directory = tmp / name
    data = {"pilot": [{"folio": folio, "s1_image_id": frame}],
            "paths": {"registration": str(directory)}}
    path.write_text(yaml.safe_dump(data))
    hash_ = Config.load(path).hash
    pins = {}
    for table in BOX_TABLES + (() if model else S2_TABLES):
        model_prefix = "model_" if model and table in ("box_pages", "boxes") else ""
        schema, _ = load_schema(SCHEMAS / f"l1_{model_prefix}{table}.v1.json")
        row = {}
        for f in schema:
            if pa.types.is_string(f.type):
                row[f.name] = "test"
            elif pa.types.is_list(f.type):
                row[f.name] = []
            elif pa.types.is_boolean(f.type):
                row[f.name] = False
            else:
                row[f.name] = 1
        row.update(folio=folio, config_hash=hash_)
        if table == "boxes":
            row.update(box_index=index, it_word_index=index, it_locus_id=f"{folio}.1", line_id=f"{folio}.1",
                       x=float(10 * index))
            if model:
                row.update(source_reader="IT", source_word_index=index)
        if table == "box_lines":
            row["line_id"] = f"{folio}.1"
        dest = directory / f"{table}.parquet"
        write_parquet([row], schema, dest)
        pins[table] = hashlib.sha256(dest.read_bytes()).hexdigest()
    return {"config": str(path), "sha256": pins}


def recipe(tmp):
    fitted = source(tmp, "fit", "fa", "101", False, 0)
    left = source(tmp, "left", "fa", "102", True, 1)
    return {
        "pilot": [{"folio": "fa", "s1_image_id": "101", "s2": True},
                  {"folio": "left_scan", "s1_image_id": "102", "transcription_folio": "fa"}],
        "project": {"layer_versions": {"l1": "test-version"}},
        "paths": {"registration": str(tmp / "out"), "schemas": str(SCHEMAS)},
        "registration": {"boxes": {"bridge_reader": "IT"}, "assembly": {
            "default_source": "fit", "s2_source": "fit", "page_sources": {"left_scan": "left"},
            "sources": {"fit": fitted, "left": left},
        }},
    }


def test_assembly_stamps_all_rows_and_preserves_distinct_frames(tmp_path):
    cfg = Config(recipe(tmp_path), tmp_path / "cfg", tmp_path)
    assemble(cfg)
    l1 = cfg.path_of("registration")
    for table in BOX_TABLES + S2_TABLES:
        rows = pq.read_table(l1 / f"{table}.parquet").to_pylist()
        assert {r["config_hash"] for r in rows} == {cfg.hash}
        assert {r["layer_version"] for r in rows} == {"test-version"}
        assert {r["transcription_folio"] for r in rows} == {"fa"}
        sources = [(r["folio"], r["s1_image_id"], r["box_source"]) for r in rows]
        assert sources == [("fa", "101", "fit")] + ([("left_scan", "102", "left")] if table in BOX_TABLES else [])
    fitted, model = pq.read_table(l1 / "boxes.parquet").to_pylist()
    assert fitted["votes"] is None and model["votes"] == 1
    assert fitted["source_reader"] is None and model["source_reader"] == "IT"
    assert fitted["line_id"] == model["line_id"] == "fa.1"
    assert model["source_config_hash"] == Config.load(tmp_path / "left.yaml").hash

    # A failed rebuild cannot replace the active set.
    prev = (l1 / "boxes.parquet").resolve()
    (tmp_path / "fit/s2_tiles.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        assemble(cfg)
    assert (l1 / "boxes.parquet").resolve() == prev


def test_rejects_wrong_image_and_repeated_target(tmp_path):
    data = recipe(tmp_path)
    cfg = Config(data, tmp_path / "cfg", tmp_path)
    data["pilot"][1]["s1_image_id"] = "999"
    with pytest.raises(ValueError, match="different S1 frame"):
        assemble(cfg)
    data["pilot"][1]["s1_image_id"] = "102"
    data["registration"]["assembly"]["sources"]["left"] = source(tmp_path, "left", "fa", "102", True, 0)
    with pytest.raises(ValueError, match="repeated across physical frames"):
        assemble(cfg)
    assert not cfg.path_of("registration").exists()


def add_fill_source(tmp, index):
    data = recipe(tmp)
    spec = data["registration"]["assembly"]
    spec["additional_box_sources"] = ["fill"]
    spec["sources"]["fill"] = source(tmp, "fill", "fa", "101", True, index)
    return Config(data, tmp / "cfg", tmp)


def test_supplement_retains_the_fitted_boxes_and_transforms(tmp_path):
    cfg = add_fill_source(tmp_path, 2)
    assemble(cfg)
    l1 = cfg.path_of("registration")
    boxes = pq.read_table(l1 / "boxes.parquet").to_pylist()
    assert [(b["folio"], b["box_source"], b["box_index"], b["it_word_index"], b["x"]) for b in boxes] == [
        ("fa", "fit", 0, 0, 0.), ("fa", "fill", 1, 2, 20.), ("left_scan", "left", 1, 1, 10.),
    ]
    assert boxes[1]["source_config_hash"] == Config.load(tmp_path / "fill.yaml").hash
    for name in ("box_pages", "box_lines"):
        page = pq.read_table(l1 / f"{name}.parquet", filters=[("folio", "=", "fa")]).to_pylist()
        assert [(r["box_source"], r["n_boxes"]) for r in page] == [("fit", 1), ("fill", 1)]
    previous = (l1 / "boxes.parquet").resolve()
    (tmp_path / "fill/boxes.parquet").write_bytes(b"partial source update")
    with pytest.raises(ValueError, match="SHA-256"):
        assemble(cfg)
    assert (l1 / "boxes.parquet").resolve() == previous


def test_reviewed_model_owner_recounts_only_its_original_source_lines(tmp_path, monkeypatch):
    data = recipe(tmp_path)
    data["registration"]["assembly"]["relink_fitted"] = {"folios": []}
    cfg = Config(data, tmp_path / "cfg", tmp_path)

    def relink(boxes, config):
        source, = [b for b in boxes if b["box_source"] == "left"]
        source["line_id"] = "fa.3"
        return {("left_scan", "left")}

    monkeypatch.setattr("voynich_glyphs.registration.relink.relink_fitted", relink)
    assemble(cfg)
    directory = cfg.path_of("registration")
    lines = pq.read_table(directory / "box_lines.parquet").to_pylist()
    assert [(r["folio"], r["box_source"], r["line_id"], r["n_boxes"]) for r in lines] == [
        ("fa", "fit", "fa.1", 1), ("left_scan", "left", "fa.3", 1)]
    pages = pq.read_table(directory / "box_pages.parquet").to_pylist()
    assert all(r["n_lines"] == 1 for r in pages)


@pytest.mark.parametrize("index", [0, 1])
def test_supplement_cannot_repeat_an_existing_target_on_either_frame(tmp_path, index):
    cfg = add_fill_source(tmp_path, index)
    with pytest.raises(ValueError, match="additional source repeats a registered target"):
        assemble(cfg)


def test_supplement_cannot_repeat_geometry_under_another_identity(tmp_path):
    cfg = add_fill_source(tmp_path, 2)
    path = tmp_path / "fill/boxes.parquet"
    table = pq.read_table(path)
    rows = table.to_pylist()
    rows[0]["x"] = 0.1
    write_parquet(rows, table.schema, path)
    cfg["registration"]["assembly"]["sources"]["fill"]["sha256"]["boxes"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="repeats registered geometry"):
        assemble(cfg)


def test_page_override_is_hashed_after_loading_inherited_pages(tmp_path):
    (tmp_path / "base.yaml").write_text("pilot: [{folio: fa, s1_image_id: '1'}, {folio: fb, s1_image_id: '2'}]")
    p = tmp_path / "override.yaml"
    p.write_text("extends: base.yaml\npage_overrides: {fa: {s1_image_id: '3'}}")
    cfg = Config.load(p)
    assert cfg.page("fa")["s1_image_id"] == "3" and cfg.page("fb")["s1_image_id"] == "2"
    assert cfg.hash != Config.load(tmp_path / "base.yaml").hash
    p.write_text("extends: base.yaml\npage_overrides: {missing: {s1_image_id: '1'}}")
    with pytest.raises(ValueError, match="unknown page overrides"):
        Config.load(p)


def test_index_checks_the_owner_of_each_table_and_uses_physical_page_metadata(tmp_path):
    from voynich_glyphs.config import deep_merge
    from voynich_glyphs.qa import index

    base = Config.load(Path(__file__).resolve().parents[1] / "configs/pilot.yaml")
    shared = {"paths": {"transcriptions": str(tmp_path / "transcriptions"),
                         "l0_manifest": str(tmp_path / "sources.parquet")}}
    source_path = tmp_path / "shared.yaml"
    source_path.write_text(yaml.safe_dump(shared))
    src = Config.load(source_path)
    for name in ("words", "lines"):
        (tmp_path / "transcriptions").mkdir(exist_ok=True)
        pq.write_table(pa.table({"reader": ["ZL"], "folio": ["fa"], "hand": ["2"], "language": ["A"],
                                 "illustration": ["P"], "config_hash": [src.hash], "layer_version": ["1"]}),
                       tmp_path / f"transcriptions/{name}.parquet")
    pq.write_table(pa.table({"config_hash": [src.hash], "layer_version": ["1"]}), tmp_path / "sources.parquet")
    paths = {key: str(tmp_path / key) for _, key, _ in index.LAYER_TABLES}
    data = deep_merge(base.data, {
        "pilot": [{"folio": "left_scan", "transcription_folio": "fa"}],
        "paths": {**paths, **shared["paths"], "qa": str(tmp_path)},
        "registration": {"assembly": {"default_source": "fitted", "sources": {"fitted": {"config": str(source_path)}}}}
    })
    cfg = Config(data, tmp_path / "cfg", tmp_path)
    report = index.write(cfg).read_text()
    assert "Shared inputs retain" in report and "Unexpected config hashes" not in report
    assert "| left_scan | 2 | A | P |" in report
    assert "Missing tables" in report
    pq.write_table(pa.table({"config_hash": ["stale"], "layer_version": ["1"]}), tmp_path / "sources.parquet")
    report = index.write(cfg).read_text()
    assert "Unexpected config hashes: sources.parquet (L0)." in report


def test_subset_reads_the_pinned_supplement_and_selects_only_its_frames(tmp_path):
    cfg = add_fill_source(tmp_path, 2)
    cfg.data["pilot"] = [page for page in cfg["pilot"] if page["folio"] == "left_scan"]
    assemble(cfg)
    boxes = pq.read_table(cfg.path_of("registration") / "boxes.parquet").to_pylist()
    assert [(r["folio"], r["box_source"]) for r in boxes] == [("left_scan", "left")]
    (tmp_path / "fill/boxes.parquet").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256"):
        assemble(cfg)
