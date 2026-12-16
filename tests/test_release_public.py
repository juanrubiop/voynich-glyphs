"""Public package: byte-identical copies checked against the pinned private manifest, and a generated card."""

from __future__ import annotations

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from voynich_glyphs.config import Config
from voynich_glyphs.release import public
from voynich_glyphs.sources.http import sha256_file

TABLES = {
    "tables/units.parquet": ("l10_units", {"folio": ["f1r", "f1r", "f2r"], "method": ["ZL", "cc", "ZL"]}),
    "tables/free.parquet": ("l10_free_units", {"method": ["cc", "cc_projection", "cc_projection"]}),
    "tables/labels.parquet": ("l11_suggestions", {"origin": ["free", "free", "planted"],
                                                  "suggested_sta": ["A1", None, "B2"]}),
    "tables/words.parquet": ("l2_words", {"word_id": ["w1"]}),
    "tables/status.parquet": ("l10_words", {"word_id": ["w1", "w1"]}),
    "tables/sources.parquet": ("l0_sources", {"source_id": ["S1", "S1", "S1", "S2"],
                                              "role": ["page_image"] * 3 + ["raw_tiffs"],
                                              "folio": ["f1r", "f2r", "f3r", "f1r"],
                                              "item_id": ["1", "2", "2", None]}),
}
PUBLIC_NAMES = ["data/glyphs.parquet", "data/free_glyphs.parquet", "data/free_glyph_labels.parquet",
                "data/words.parquet", "data/word_status.parquet", "data/sources.parquet"]


def _package(root):
    pkg = root / "pkg"
    for rel, (schema, cols) in TABLES.items():
        (pkg / rel).parent.mkdir(parents=True, exist_ok=True)
        table = pa.table(cols).replace_schema_metadata({"schema_name": schema, "schema_version": "1"})
        pq.write_table(table, pkg / rel)
        (pkg / "schemas").mkdir(exist_ok=True)
        (pkg / f"schemas/{schema}.v1.json").write_text("{}")
    (pkg / "qa").mkdir()
    (pkg / "qa/gaps.csv").write_text("reader,reason\nZL,too_few_edges\nGC,too_few_edges\n")
    (pkg / "qa/coverage.csv").write_text("build,reader,transcribed,covered,coverage\n"
                                         "l5,ZL,10,8,0.8\nl10_reviewed,ZL,10,9,0.9\n")
    (pkg / "licences").mkdir()
    (pkg / "licences/NOTICE.txt").write_text("notice\n")
    (pkg / "BUILD.json").write_text(json.dumps({"name": "private", "version": "v4", "config_hash": "abc"}))
    rows = ["path\tbytes\tsha256"] + [f"{p.relative_to(pkg).as_posix()}\t{p.stat().st_size}\t{sha256_file(p)}"
                                       for p in sorted(pkg.rglob("*")) if p.is_file()]
    (pkg / "MANIFEST.tsv").write_text("\n".join(rows) + "\n")
    return pkg


def _config(root, pkg, manifest_sha256):
    sources = list(TABLES) + ["qa/gaps.csv"]
    files = {name: {"source": src, "description": f"about {name}"}
             for name, src in zip(PUBLIC_NAMES + ["data/gaps.csv"], sources)}
    data = {"paths": {"source_package": str(pkg), "release": str(root / "out")},
            "public": {"name": "glyphs", "version": "1.0.0", "release_date": "2026-12-15", "title": "T",
                       "description": "D", "creators": ["Doe, Jane"], "licence": "CC-BY-4.0",
                       "keywords": ["Some Word"], "source_manifest_sha256": manifest_sha256, "files": files,
                       "coverage_table": "qa/coverage.csv", "coverage_build": "l10_reviewed",
                       "free_method": "cc_projection", "licence_files": ["licences/NOTICE.txt"],
                       "methods": {"RF": "r", "ZL": "z", "cc": "c"}}}
    path = root / "public.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return Config.load(path)


def test_public_package(tmp_path):
    pkg = _package(tmp_path)
    out = public.build(_config(tmp_path, pkg, sha256_file(pkg / "MANIFEST.tsv")))
    for name, (src, _) in zip(PUBLIC_NAMES, TABLES.items()):
        assert sha256_file(out / name) == sha256_file(pkg / src)
    assert (out / "licences/NOTICE.txt").is_file() and (out / "schemas/l10_units.v1.json").is_file()
    card = (out / "README.md").read_text()
    front = yaml.safe_load(card.split("---")[1])
    assert front["license"] == "cc-by-4.0" and front["tags"] == ["some-word"]
    assert front["configs"][0] == {"config_name": "glyphs", "data_files": "data/glyphs.parquet", "default": True}
    assert "| ZL | 10 | 9 | 90.00% |" in card and "| `data/gaps.csv` | 2 | about data/gaps.csv |" in card
    assert "covers 3 page entries on 2 scans, foldouts included; 2\nof them have glyphs" in card
    assert "(2 glyphs)" in card and "Of these glyphs, 1 have a suggested label" in card
    assert "| `ZL` | 2 | z |" in card and "| `RF` | 0 | r |" in card
    citation = yaml.safe_load((out / "CITATION.cff").read_text())
    assert citation["authors"] == [{"family-names": "Doe", "given-names": "Jane"}]
    build = json.loads((out / "BUILD.json").read_text())
    assert build["files"]["data/glyphs.parquet"] == {"source": "tables/units.parquet",
                                                     "schema": "schemas/l10_units.v1.json", "rows": 3}
    listed = {line.split("\t")[0] for line in (out / "MANIFEST.tsv").read_text().splitlines()[1:]}
    assert listed == {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()} - {"MANIFEST.tsv"}


def test_refuses_unpinned_or_changed_source(tmp_path):
    pkg = _package(tmp_path)
    with pytest.raises(public.SourceMismatch, match="config pins"):
        public.build(_config(tmp_path, pkg, "0" * 64))
    (pkg / "qa/gaps.csv").write_text("reader,reason\nZL,changed\n")
    with pytest.raises(public.SourceMismatch, match="differs from the source manifest"):
        public.build(_config(tmp_path, pkg, sha256_file(pkg / "MANIFEST.tsv")))


def test_links_reach_card_and_citation(tmp_path):
    pkg = _package(tmp_path)
    cfg = _config(tmp_path, pkg, sha256_file(pkg / "MANIFEST.tsv"))
    cfg.data["public"]["links"] = {"code": "https://example.org/code", "doi": "10.5281/zenodo.1", "huggingface": None}
    out = public.build(cfg)
    card = (out / "README.md").read_text()
    assert "Code: https://example.org/code · DOI: https://doi.org/10.5281/zenodo.1\n" in card
    assert "Hugging Face" not in card
    citation = yaml.safe_load((out / "CITATION.cff").read_text())
    assert citation["doi"] == "10.5281/zenodo.1" and citation["repository-code"] == "https://example.org/code"
    assert "url" not in citation
