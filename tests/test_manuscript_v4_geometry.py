import csv
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.compose_manuscript_v4 import free_table, last_placements, word_tables
from voynich_glyphs.config import Config
from voynich_glyphs.words.build import PAGE_META, word_id


def parquet(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


def config(root, name):
    return Config({"paths": {k: str(root / name / p) for k, p in
                            [("processed", ""), ("registration", "l1"), ("words", "l2"),
                             ("transcriptions", "transcriptions")]},
                   "glyphs": {"readers": ["ZL", "GC", "RF"],
                              "qa": {"iou_threshold": 0.5, "baseline_method": "cc"}},
                   "project": {"layer_versions": {"l1": "1", "l2": "2", "l6": "6"}},
                   "registration": {"boxes": {"bridge_reader": "IT"}}, "words": {"metadata_reader": "ZL"},
                   "recover": {"free_segmentation": {}}}, Path(name), root)


def test_native_placement_keeps_split_reader_links_physical_frame_and_line_order(tmp_path):
    cfg, quality, last = (config(tmp_path, name) for name in ("v4", "quality", "last"))
    frame, locus = "left-photo", "f1v.8"
    l1 = quality.path_of("registration")
    parquet(l1 / "box_pages.parquet", [dict(folio=frame, s1_width=100, s1_height=100,
                                             s1_image_id="photo", transcription_folio="f1v")])
    parquet(l1 / "boxes.parquet", [dict(folio=frame, box_index=5, source_reader=None,
                                          source_word_index=None, it_word_index=2)])
    l2 = quality.path_of("words")
    parquet(l2 / "words.parquet", [dict(word_id="old", folio=frame, box_index=5, line_id=locus,
                                         order_in_line=0, box_x=20)])
    (l2 / "run.json").write_text(json.dumps({"pages": [{"folio": frame, "ink_threshold": 0.25}]}))
    trans = cfg.path_of("transcriptions")
    parquet(trans / "lines.parquet", [dict(reader=rd, locus_id=locus, locus_type="P0",
                                             **dict.fromkeys(PAGE_META, "A")) for rd in ("IT", "RF", "ZL")])
    parquet(trans / "words.parquet", [dict(reader=rd, locus_id=locus, word_index=i, eva_first="o", native="A1",
                                            sep_after="line_end") for rd, i in [("IT", 1), ("RF", 1), ("RF", 2)]])
    wid = word_id(frame, (1, 2, 6, 8), "last_word_placement")
    common = dict(word_id=wid, folio=frame, locus_id=locus, x0=1, y0=2, x1=7, y1=10,
                  source_reader="IT", source_word_index=1, reader="RF")
    path = last.path_of("processed") / "placement/placements.csv"
    path.parent.mkdir(parents=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, [*common, "word_index"])
        writer.writeheader()
        writer.writerows([dict(common, word_index=i) for i in [2, 1]])
    registration, words, reordered = last_placements(cfg, quality, last)
    assert reordered == {"old"}
    new, old = words
    assert (new["order_in_line"], old["order_in_line"], new["box_index"]) == (0, 1, 6)
    assert new["word_id"] == wid and new["rf_word_indices"] == [1, 2]
    assert new["rf_alignment"] == "split" and new["zl_alignment"] == "unmatched"
    assert not new["snapped"] and new["ink_px"] == 0
    assert registration["boxes"][0]["source_config_hash"] == last.hash
    assert registration["box_pages"][0]["transcription_folio"] == "f1v"


def test_recut_uses_original_v3_only_on_pages_with_new_widths(tmp_path, monkeypatch):
    cfg, quality, v3 = (config(tmp_path, n) for n in ("v4", "quality", "v3"))
    rel = Path("l10_reviewed/free_units.parquet")
    source = dict(folio="f1", cand_id="c", method="cc_projection", unit_id="v3", config_hash=v3.hash)
    parquet(v3.path_of("processed") / rel, [source])
    current = [dict(source, unit_id=u, config_hash=quality.hash) for u in ("quality-a", "quality-b")]
    current.append(dict(current[0], folio="f2", unit_id="other-folio"))
    parquet(quality.path_of("processed") / rel, current)
    calls = []

    def refine(rows, advance, policy):
        calls.append((rows, advance))
        return [dict(rows[0], unit_id="final")]

    monkeypatch.setattr("scripts.compose_manuscript_v4.refine_candidate", refine)
    stage = tmp_path / "stage"
    delta = free_table(cfg, v3, quality, stage, "l10_reviewed", {"f1": {"before": 6, "after": 5}})
    assert calls == [([source], 5)]
    assert delta == {"new_vs_quality": ["final"], "retired_vs_quality": ["quality-a", "quality-b"]}
    rows = pq.read_table(stage / rel)
    assert rows["unit_id"].to_pylist() == ["final", "other-folio"]
    assert rows["config_hash"].unique().to_pylist() == [cfg.hash]


def test_partial_word_status_counts_and_agreement_use_original_positions(tmp_path):
    cfg, quality = (config(tmp_path, n) for n in ("v4", "quality"))
    l5 = quality.path_of("processed") / "l5"
    old = dict(word_id="other", folio="f1", method="RF", position=0, reader_word_index=0, source="S1",
               threshold=0.5, unit_id="other-id", label="A1", family="A", member="1", axis_min=0., axis_max=1.,
               axis_dx=1., axis_dy=0., x_min=0., x_max=1., region_x0=0, region_y0=0, region_w=1,
               region_h=1, rle=[0, 1], edge_ids=["edge"], cost=None, layer_version="5", config_hash=quality.hash)
    parquet(l5 / "units.parquet", [old])
    parquet(l5 / "words.parquet", [dict(word_id="new", method="ZL", n_units=0)])
    (l5 / "run.json").write_text(json.dumps({"layer_version": "5"}))
    rows = [dict(old, word_id="new", method=rd, unit_id=rd, locus_id="f1.2", position=3)
            for rd in cfg["glyphs"]["readers"]]
    owner = {"folio": "f1"}
    sequences = {}
    for u in rows:
        rd = u["method"]
        owner.update({rd.lower() + "_" + k: v for k, v in
                      [("locus_id", "f1.2"), ("word_indices", [0]), ("alignment", "1:1")]})
        sequences[rd, "f1.2", 0] = "partial"
    changes = {}
    word_tables(cfg, quality, "l5", rows, {"new": owner}, sequences,
                lambda rel, **kw: changes.update({rel: kw}))
    words = changes["l5/words.parquet"]["additions"]
    assert all(w["n_units"] == 1 and w["status"] == "partial_last_word" for w in words)
    assert {u["position"] for u in changes["l5/units.parquet"]["additions"]} == {3}
    assert [w["n_same_family"] for w in changes["l6/words.parquet"]["additions"] if w["method_b"] == "all"] == [1]
    assert all(p["position_a"] == p["position_b"] == 3 for p in changes["l6/positions.parquet"]["additions"])
