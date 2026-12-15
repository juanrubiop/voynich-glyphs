"""Transcription coverage follows reader tokens through splits, merges and partial scans."""

import csv
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.compare_l10 import compare_l10, free_writing
from scripts.compare_manuscript import summarize
from voynich_glyphs.config import Config
from voynich_glyphs.sources.http import sha256_file


@pytest.fixture
def pipeline(tmp_path):
    cfg = Config({
        "pilot": [{"folio": "f1"}, {"folio": "left", "transcription_folio": "f1"}, {"folio": "f2"}],
        "glyphs": {"readers": ["ZL"]},
        "registration": {"boxes": {"bridge_reader": "IT", "exclude_pages": {"f2": "fit rejected"}}},
        "words": {"metadata_reader": "ZL", "align": {"max_group": 3, "gap": .7, "group_penalty": .15}},
        "paths": {k: k for k in ("processed", "registration", "transcriptions", "words", "glyphs", "agreement")},
    }, tmp_path / "cfg", tmp_path)

    def write(layer, name, rows):
        path = cfg.path_of(layer)
        path.mkdir(exist_ok=True)
        chash = cfg.hash if layer != "transcriptions" else "shared"
        pq.write_table(pa.Table.from_pylist([dict(config_hash=chash, **r) for r in rows]), path / f"{name}.parquet")

    write("transcriptions", "lines", [dict(reader="ZL", folio="f1", illustration="H")])
    write("transcriptions", "words", [
        dict(reader=rd, folio=f, locus_id=lid, word_index=i, eva_first=word)
        for rd, f, lid, words in [
            ("ZL", "f1", "f1.2", ["a", "b", "c", "d", "e"]), ("IT", "f1", "f1.2", ["ab", "c", "d", "e"]),
            ("ZL", "f1", "f1.3", ["a"]), ("ZL", "f2", "f2.1", ["b"]),
            # Subset runs share the complete transcription tables.
            ("ZL", "f3", "f3.1", ["d"]), ("IT", "f3", "f3.1", ["d"]),
        ] for i, word in enumerate(words)
    ])
    write("registration", "boxes", [dict(folio=f, box_index=i, line_id="f1.2", it_locus_id="f1.2")
                                     for f, i in [("f1", 0), ("left", 1), ("left", 2), ("f1", 3)]])
    write("words", "words", [
        dict(folio=f, word_id=wid, box_index=it_idx, it_locus_id="f1.2", it_word_index=it_idx,
             zl_locus_id="f1.2", zl_word_indices=idx, zl_alignment=kind)
        for f, wid, idx, it_idx, kind in [
            ("f1", "r", [0, 1], 0, "split"), ("left", "l", [2], 1, "merge"),
            ("left", "ll", [2], 2, "merge"), ("f1", "rr", [3], 3, "1:1"),
        ]
    ])
    write("glyphs", "words", [dict(word_id=wid, method=rd, status=st, n_units=n) for wid, rd, st, n in [
        ("r", "ZL", "aligned", 2), ("l", "ZL", "aligned_merged", 1), ("ll", "ZL", "aligned_merged", 1),
        ("rr", "ZL", "too_few_edges", 0), ("rr", "cc", "aligned", 1),
    ]])
    write("glyphs", "units", [
        dict(word_id=wid, folio=f, method=rd, reader_word_index=idx)
        for wid, f, rd, idx in [
            ("r", "f1", "ZL", 0), ("r", "f1", "ZL", 1), ("l", "left", "ZL", 2),
            ("ll", "left", "ZL", 2), ("rr", "f1", "cc", None),
        ]
    ])
    write("agreement", "words", [dict(word_id="r", folio="f1", method_b="all", n_same_family=1, n_a=2),
                                  dict(word_id="l", folio="left", method_b="all", n_same_family=1, n_a=1),
                                  dict(word_id="ll", folio="left", method_b="all", n_same_family=1, n_a=1)])

    return cfg


def test_token_coverage_across_scans(pipeline):
    cfg = pipeline
    result = summarize(cfg)
    assert result["coverage"] == [dict(reader="ZL", transcribed=7, covered=3, coverage=3/7)]
    assert result["bridge_coverage"] == [dict(bridge="IT", transcribed=4, with_box=4,
                                              with_any_reader_units=3, coverage=.75)]
    f1, f2 = result["pages"]
    assert f1["agreement"] == 3/4 and f1["ZL_units"] == 4 and f1["units"] == 5
    assert f1["ZL_one_to_one"] == 1/4 and f2["agreement"] is None
    assert [(r["locus_id"], r["word_index"], r["reason"]) for r in result["missing_words"]] == [
        ("f1.2", 3, "too_few_edges"), ("f1.2", 4, "aligned source word has no linked box"),
        ("f1.3", 0, "no registered box linked to locus"), ("f2.1", 0, "excluded fit"),
    ]

    input_hash = cfg.hash
    recovered = cfg.root / "recovered"
    recovered.mkdir()
    result_hash = "archived_result"
    for src, name in [(cfg.path_of("glyphs") / "words.parquet", "words"),
                      (cfg.path_of("glyphs") / "units.parquet", "units"),
                      (cfg.path_of("agreement") / "words.parquet", "agreement")]:
        rows = pq.read_table(src).to_pylist()
        pq.write_table(pa.Table.from_pylist([{**r, "config_hash": result_hash} for r in rows]),
                       recovered / f"{name}.parquet")

    cfg.data["glyphs"]["units"] = "eva"
    with pytest.raises(ValueError, match="different config"):
        summarize(cfg)
    assert summarize(cfg, input_hash=input_hash, result_hash=result_hash, recover_dir=recovered) == result
    with pytest.raises(ValueError, match="different config"):
        summarize(cfg, input_hash=input_hash, recover_dir=recovered)


def test_recovered_token_coverage(pipeline):
    cfg = pipeline
    dest = cfg.path_of("processed") / "reviewed"
    dest.mkdir(parents=True)
    source = {"config_hash": cfg.hash, "recover_config_hash": "review"}
    (dest / "run.json").write_text(json.dumps(source))

    # A refit loses one reader token in a split and recovers another box.
    for name in ("words", "units"):
        rows = pq.read_table(cfg.path_of("glyphs") / f"{name}.parquet").to_pylist()
        if name == "units":
            rows = [r for r in rows if r["reader_word_index"] != 1]
            rows.append(dict(word_id="rr", folio="f1", method="ZL", reader_word_index=3))
        else:
            for r in rows:
                if r["word_id"] in {"r", "rr"} and r["method"] == "ZL":
                    r.update(n_units=1, status="aligned")
        pq.write_table(pa.Table.from_pylist([{**r, **source} for r in rows]), dest / f"{name}.parquet")
    rows = pq.read_table(cfg.path_of("agreement") / "words.parquet").to_pylist()
    rows.append(dict(word_id="rr", folio="f1", method_b="all", n_same_family=1))
    pq.write_table(pa.Table.from_pylist([{**r, **source, "n_a": 1} for r in rows]), dest / "agreement.parquet")

    with pytest.raises(ValueError, match="different config.*recover_config_hash"):
        summarize(cfg, recover_dir=dest, recover_hash="other")

    methods = ["cc_projection", "cc_projection", "cc_projection", "cc", "folio_number"]
    free = [dict(**source, folio="left", cand_id="c", unit_id=str(i), method=m) for i, m in enumerate(methods)]
    free_path = dest / "free_units.parquet"
    pq.write_table(pa.Table.from_pylist(free), free_path)
    labels = dest.parent / "labels"
    pending = free_writing(cfg, dest, labels, "cc_projection")
    assert pending["free_units"] == pending["awaiting_labels"] == 3
    labels.mkdir()
    (labels / "run.json").write_text(json.dumps({"l10_source": source, "l10_input_sha256": {
        "free_units.parquet": sha256_file(free_path)}, "labels_config_hash": "labels"}))
    suggestions = [dict(**r, labels_config_hash="labels", origin="free", suggested_sta=sta, n_valid=n)
                   for r, sta, n in zip(free, ["A1", None, None], [3, 3, 0])]
    suggestions.append({**suggestions[0], "origin": "planted", "unit_id": "plant"})

    def write_labels(rows):
        pq.write_table(pa.Table.from_pylist(rows), labels / "suggestions.parquet")

    write_labels(suggestions)
    policy = Config({"recoveries": [{"units": "reviewed", "labels": "labels"}], "free_method": "cc_projection",
                     "output_dir": "comparison_l10"}, cfg.path, cfg.root)
    result = compare_l10(cfg, policy)
    row = result["coverage"][1]
    assert row["covered"] == 3 and row["covered_at_l5_or_build"] == 4
    assert row["gained_since_l5"] == row["lost_since_l5"] == 1
    assert row["config_hash"] == cfg.hash and row["recover_config_hash"] == "review"
    assert result["free_writing"][0] == dict(
        build="reviewed", config_hash=cfg.hash, recover_config_hash="review", comparison_config_hash=policy.hash,
        method="cc_projection", free_units=3, with_suggested_sta=1, judged_without_suggested_sta=1,
        awaiting_labels=1, folio_number_units=1, labels_config_hash="labels")
    assert [r["covered"] for r in result["sections"] if r["build"] == "reviewed"] == [3, 0]
    with (dest.parent / "comparison_l10/missing_words.csv").open() as fh:
        gaps = list(csv.DictReader(fh))
    assert [(r["locus_id"], r["word_index"], r["reason"]) for r in gaps] == [
        ("f1.2", "1", "linked reader units cover other tokens"),
        ("f1.2", "4", "aligned source word has no linked box"),
        ("f1.3", "0", "no registered box linked to locus"), ("f2.1", "0", "excluded fit")]

    write_labels(suggestions + [suggestions[0]])
    with pytest.raises(ValueError, match="duplicate suggestion"):
        free_writing(cfg, dest, labels, "cc_projection")
    write_labels([{**r, "recover_config_hash": "other"} for r in suggestions])
    with pytest.raises(ValueError, match="different config"):
        free_writing(cfg, dest, labels, "cc_projection")
