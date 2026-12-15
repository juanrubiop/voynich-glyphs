"""Word-box comparison uses the identities in the transcription and the reference reading."""

import pytest

from voynich_glyphs.registration.model_tables import Target
from voynich_glyphs.registration.model_validation import compare_words


def test_repeated_readings_and_mislinked_reference():
    targets = [Target(i, "f.1", i, "C", t, "IT") for i, t in enumerate(("aaa", "aaa", "bb", "cc", "??"))]
    ref = [
        {"box_index": i, "it_locus_id": "f.1", "it_word_index": linked_index, "box_text": targets[i].text,
         "x": i * 10., "y": 0., "w": 10., "h": 10.}
        for i, linked_index in enumerate((0, 1, 0, 2))
    ]
    # The placement at x=0 belongs to word 1. Its overlap with word 0 must never count.
    model = [{"box_index": i, "line_id": "f.1", "source_word_index": i, "source_reader": "IT",
              "x": x, "y": 0., "w": 10., "h": 10.} for i, x in [(1, 0.), (2, 20.)]]
    rows, page = compare_words("f", targets, model, ref, "IT", "?", .5, "1", "hash")
    assert [r["iou"] for r in rows] == [None, 0., 1., None, None]
    assert [r["reference_status"] for r in rows] == [
        "existing_link", "existing_link", "unique_residual_reading", "unique_residual_reading", "absent"]
    assert page["found"] == 2 and page["missing"] == 3 and page["uniquely_referenced"] == 4
    assert page["share_passing_found"] == page["median_iou_found"] == .5
    assert page["share_passing_missing_as_zero"] == .25 and page["median_iou_missing_as_zero"] == 0.
    assert all(r["config_hash"] == "hash" for r in rows)


def test_ambiguous_residual_reading_and_duplicate_predictions():
    targets = [Target(i, "f.1", i, "P", "a", "IT") for i in range(2)]
    ref = [{"box_index": 0, "box_text": "a", "it_locus_id": None, "it_word_index": None}]
    _, page = compare_words("f", targets, [], ref, "IT", "?", .5, "1", "hash")
    assert page["ambiguous_reference"] == 2 and page["median_iou_missing_as_zero"] is None
    b = {"source_reader": "IT", "line_id": "f.1", "source_word_index": 0}
    with pytest.raises(ValueError, match="duplicate"):
        compare_words("f", targets, [b, b], ref, "IT", "?", .5, "1", "hash")


def test_empty_model_boxes_flow_through_downstream(tmp_path):
    import pyarrow.parquet as pq
    import yaml

    from voynich_glyphs.config import Config, REPO_ROOT
    from voynich_glyphs.glyphs.__main__ import main as glyphs
    from voynich_glyphs.ink.__main__ import main as ink
    from voynich_glyphs.schema import load_schema, write_parquet
    from voynich_glyphs.strokes.__main__ import main as strokes
    from voynich_glyphs.words.__main__ import main as words

    path = tmp_path / "empty.yaml"
    paths = {k: str(tmp_path / k) for k in ("registration", "transcriptions", "words", "ink", "strokes",
                                              "glyphs", "agreement", "qa")}
    path.write_text(yaml.safe_dump({"extends": str(REPO_ROOT / "configs/manuscript_modelboxes.yaml"),
                                    "pilot": [{"folio": "test", "s2": False}], "paths": paths}))
    cfg = Config.load(path)
    for table, folder, name in [("l1_model_boxes", "registration", "boxes"),
                                ("transcription_words", "transcriptions", "words"),
                                ("transcription_lines", "transcriptions", "lines")]:
        schema = load_schema(cfg.path_of("schemas") / f"{table}.v1.json")[0]
        write_parquet([], schema, cfg.path_of(folder) / f"{name}.parquet")

    for module in (words, ink, strokes, glyphs):
        assert module(["--config", str(path)]) == 0
    assert pq.read_table(cfg.path_of("agreement") / "positions.parquet").num_rows == 0


def test_page_rerun_with_zero_boxes_detects_stale_downstream(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from voynich_glyphs.config import Config
    from voynich_glyphs.registration.model_validation import downstream_proxies

    cfg = Config({"paths": {"words": "l2", "agreement": "l6"}, "words": {"readers": ["ZL"]}}, tmp_path, tmp_path)
    assert downstream_proxies(cfg, "f", [])["l6_agreement_share"] is None
    d = cfg.path_of("words")
    d.mkdir()
    pq.write_table(pa.Table.from_pylist([{
        "folio": "f", "config_hash": cfg.hash, "box_index": 0, "box_x": 1., "box_y": 2., "box_w": 3., "box_h": 4.,
    }]), d / "words.parquet")
    with pytest.raises(ValueError, match="rerun with --downstream"):
        downstream_proxies(cfg, "f", [])
