import csv

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from scripts.audit_fill import audit_model, check_reviewed_conflict, check_reviewed_ring, coverage_changes, indexed, same_fields
from voynich_glyphs.config import Config
from voynich_glyphs.sources.http import sha256_file


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_checks_every_requested_and_accepted_target(tmp_path):
    targets = tmp_path / "targets.csv"
    identity = dict(frame="left", reader="R", locus_id="f.1", word_index=0)
    write_csv(targets, [dict(identity, folio="f"), dict(identity, folio="f", word_index=1)])
    cfg = {"paths": {"qa": str(tmp_path / "qa")},
           "pilot": [{"folio": "left", "s1_image_id": "image", "transcription_folio": "f"}],
           "model_fill": {"targets": str(targets), "sha256": {"targets": sha256_file(targets)},
                          "max_existing_overlap": .5, "min_ink_ratio": 1.}}
    path = tmp_path / "fill.yaml"
    path.write_text(yaml.safe_dump(cfg))
    source_hash = Config.load(path).hash
    after = Config({"registration": {"assembly": {"additional_box_sources": ["fill"],
                   "sources": {"fill": {"config": str(path)}}}}}, tmp_path / "after", tmp_path)
    audit = dict(identity, raw="(2., 4., 7., 10.)", raw_overlap=.2, refined="(3., 5., 8., 11.)",
                 refined_overlap=.3, ink_ratio=2., result="placed", config_hash=source_hash)
    reports = tmp_path / "qa/model_fill/left.csv"
    write_csv(reports, [audit, dict(audit, word_index=1, result="no assigned ink")])
    box = dict(folio="left", source_reader="R", line_id="f.1", source_word_index=0,
               s1_image_id="image", transcription_folio="f", source_config_hash=source_hash,
               frame_x=2., frame_y=4., frame_w=5., frame_h=6., x=3., y=5., w=5., h=6.,
               coverage_word=2., box_source="fill")
    assert audit_model(after, [box]) == {"placed": 1, "no assigned ink": 1}
    with pytest.raises(ValueError, match="missing from L1"):
        audit_model(after, [])
    with pytest.raises(ValueError, match="geometry differs"):
        audit_model(after, [dict(box, x=4.)])
    with pytest.raises(ValueError, match="target/frame/source"):
        audit_model(after, [dict(box, source_word_index=1)])
    write_csv(reports, [audit])
    with pytest.raises(ValueError, match="requested targets"):
        audit_model(after, [box])


def test_summary_recovers_logical_word_identities_and_reports_regressions():
    def row(i, rev, reason):
        return dict(build=rev, config_hash=rev, reader="R", folio="f", locus_id="f.1",
                    word_index=i, reason=reason)
    rows = [row(0, "v1", "no box"), row(1, "v1", "no box"), row(1, "v2", "too few edges"),
            row(2, "v2", "no graph")]
    changes = list(coverage_changes(rows, {"v1": "v1", "v2": "v2"}))
    assert [(r["word_index"], r["outcome"]) for r in changes] == [(0, "gained"), (1, "still missing"), (2, "lost")]
    assert changes[1]["baseline_reason"] == "no box" and changes[1]["fill_reason"] == "too few edges"
    with pytest.raises(ValueError, match="repeated word"):
        list(coverage_changes([*rows, rows[0]], {"v1": "v1", "v2": "v2"}))


def test_reviewed_split_word_cannot_be_searched_on_the_other_frame(tmp_path):
    word = dict(reader="R", locus_id="f.1", word_index=0)
    target_path = tmp_path / "targets.csv"
    targets = [dict(word, frame=frame) for frame in ["left", "right"]]
    write_csv(target_path, targets)
    src = {"paths": {"qa": str(tmp_path / "qa")}, "model_fill": {
        "targets": str(target_path), "sha256": {"targets": sha256_file(target_path)},
        "reviewed_frame_words": [targets[0]]}}
    cfg = tmp_path / "source.yaml"
    cfg.write_text(yaml.safe_dump(src))
    after = Config({"registration": {"assembly": {"additional_box_sources": ["fill"],
                   "sources": {"fill": {"config": str(cfg)}}}}}, tmp_path / "cfg", tmp_path)
    reports = tmp_path / "qa/model_fill/words.csv"
    rows = [dict(r, result="no assigned ink", config_hash=Config.load(cfg).hash) for r in targets]
    write_csv(reports, rows)
    with pytest.raises(ValueError, match="outside its reviewed physical frame"):
        audit_model(after, [])
    rows[1]["result"] = "reviewed word on other physical frame"
    write_csv(reports, rows)
    assert audit_model(after, []) == {"no assigned ink": 1, "reviewed word on other physical frame": 1}


def test_baseline_rectangle_cannot_move_or_disappear():
    rows = indexed([dict(f="a", i=0, x=2)], ["f", "i"])
    for changed in [[], [dict(f="a", i=1, x=2)], [dict(f="a", i=0, x=3)]]:
        with pytest.raises(ValueError, match="baseline geometry or identity changed"):
            same_fields(rows, indexed(changed, ["f", "i"]), ["x"])


def test_reviewed_overlap_exempts_only_the_verified_next_line(tmp_path):
    spec = dict(s1_image_id="photo", reader="R", locus="f.2", word_indices=[1], anchor_indices=[0, 2],
                max_center_offset_heights=.3, min_snap_iou=.7,
                conflict_box=dict(box_index=0, it_locus_id="f.3", it_word_index=0, text="word"))
    cfg = Config({"paths": {"registration": str(tmp_path), "words": str(tmp_path)}, "model_fill": {
        "reviewed_conflicts": {"f": spec}, "max_existing_overlap": .5}}, tmp_path / "cfg", tmp_path)
    old = dict(folio="f", box_index=0, box_text="word", it_locus_id="f.3", it_word_index=0,
               x=20, y=12, w=15, h=10)
    new = [dict(old, box_index=i + 1, s1_image_id="photo", source_reader="R", line_id="f.2",
                source_word_index=i, x=x, y=10, w=10, h=10) for i, x in enumerate([0, 20, 40])]
    audit = dict(reviewed_conflict_box="0", raw="(20, 10, 30, 20)", refined="(20, 10, 30, 20)",
                 exclusive_resnap="(20, 10, 30, 20)")
    table = tmp_path / "boxes.parquet"
    pq.write_table(pa.Table.from_pylist([old, *new]), table)
    pq.write_table(pa.Table.from_pylist([dict(new[1], snapped=True)]), tmp_path / "words.parquet")
    check_reviewed_conflict(cfg, cfg, new[1], audit, new)
    pq.write_table(pa.Table.from_pylist([old, *new, dict(old, box_index=4)]), table)
    with pytest.raises(ValueError, match="overlaps another word"):
        check_reviewed_conflict(cfg, cfg, new[1], audit, new)


def test_reviewed_ring_requires_the_same_anchor_interval_and_other_words_to_be_clear(tmp_path):
    refs = [dict(box_index=i, it_locus_id=lid, it_word_index=i) for i, lid in enumerate(["f.2", "f.1", "f.2"])]
    rule = dict(frame="f", reader="R", locus_id="f.2", word_index=0, s1_image_id="photo",
                anchors=[dict(refs[0], ink_center=[5, 15]), dict(refs[2], ink_center=[45, 15])],
                crossed_boxes=[refs[1]], max_track_distance_px=2, min_snap_iou=.7)
    cfg = Config({"paths": {"registration": str(tmp_path), "words": str(tmp_path)}, "model_fill": {
        "reviewed_ring_overlap": [rule], "max_existing_overlap": .5}}, tmp_path / "cfg", tmp_path)
    old = [dict(ref, folio="f", s1_image_id="photo", x=x, y=10, w=10, h=10)
           for ref, x in zip(refs, (0, 20, 40))]
    row = dict(old[1], box_index=3, source_reader="R", line_id="f.2", source_word_index=0)
    report = dict(reviewed_ring_boxes="[1]", raw="(20, 10, 30, 20)", refined="(20, 10, 30, 20)")
    table = tmp_path / "boxes.parquet"
    pq.write_table(pa.Table.from_pylist([*old, row]), table)
    pq.write_table(pa.Table.from_pylist([dict(row, snapped=True)]), tmp_path / "words.parquet")
    check_reviewed_ring(cfg, cfg, row, report)
    with pytest.raises(ValueError, match="outside reviewed ring interval"):
        check_reviewed_ring(cfg, cfg, row, dict(report, raw="(20, 0, 30, 10)"))
    pq.write_table(pa.Table.from_pylist([*old, row, dict(old[1], box_index=4)]), table)
    with pytest.raises(ValueError, match="overlaps another word"):
        check_reviewed_ring(cfg, cfg, row, report)
