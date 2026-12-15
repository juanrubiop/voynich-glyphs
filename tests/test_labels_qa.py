from PIL import Image

from voynich_glyphs.labels.qa import _class_examples, calibration, write_report


def test_planted_proxy_includes_abstentions_and_missing_votes():
    plants = [
        {"expected_sta": "J1", "suggested_sta": code, "n_valid": valid}
        for code, valid in (("J1", 3), ("J2", 3), (None, 3), (None, 0))
    ]
    assert calibration(plants)["J1"] == {"planted": 4, "match": 1, "suggestion": 2, "no_answer": 1}


def test_sheet_sampling_spreads_each_class_across_folios_deterministically():
    rows = [{"unit_id": uid, "folio": folio, "verdict": sta}
            for uid, folio, sta in [("b", "f1r", "A1"), ("a", "f1r", "A1"),
                                    ("c", "f2r", "A1"), ("d", "f3r", "A2")]]
    assert [r["unit_id"] for r in _class_examples(rows, 2)] == ["a", "c", "d"]


def test_split_attachments_report_per_recipient_and_paginate(tmp_path):
    cfg = {"model": {"repeats": 3, "name": "test"}, "qa": {
        "sheet_rows": 1, "sheet_columns": 1, "examples_per_class": 1,
        "cell_width_px": 245, "cell_height_px": 100, "caption_height_px": 40,
        "font_size_px": 14, "jpeg_quality": 90, "watch_folios": ["f1r"]}}
    rows = [{"cand_id": "a", "word_id": word, "folio": "f1r",
             "decision": decision, "verdict": verdict, "votes": [verdict] * 3, "n_valid": 3}
            for word, decision, verdict in [("w1", "keep", "word_ink"), ("w2", "reject", "drawing")]]
    crop = lambda row: Image.new("RGB", (20, 20))
    path = write_report(tmp_path, cfg, "c", "lc", [], [], rows, crop, crop, {"A1": "o"})
    assert "Only some recipients were rejected for 1 pieces" in path.read_text()
    assert "| A1 | o | 0 | 0 | — |" in path.read_text()
    assert sorted(p.name for p in path.parent.glob("*.jpg")) == [
        "rejected-001.jpg", "watch-001.jpg", "watch-002.jpg"]
    write_report(tmp_path, cfg, "c", "lc", [], [], rows[:1], crop, crop, {"A1": "o"})
    assert sorted(p.name for p in path.parent.glob("*.jpg")) == ["watch-001.jpg"]


def test_reviewed_report_counts_and_displays_only_additions_in_new_unit_section(tmp_path):
    cfg = {"model": {"repeats": 3, "name": "test"}, "qa": {
        "sheet_rows": 2, "sheet_columns": 2, "examples_per_class": 1,
        "cell_width_px": 245, "cell_height_px": 100, "caption_height_px": 40,
        "font_size_px": 14, "jpeg_quality": 90}}
    rows = [
        {"unit_id": uid, "folio": "f1r", "verdict": sta or "unsure", "suggested_sta": sta,
         "votes": [sta or "unsure"] * 3, "n_valid": 3}
        for uid, sta in [("old", "A1"), ("new1", "A2"), ("new2", None)]]
    shown = []

    def crop(row):
        shown.append(row["unit_id"])
        return Image.new("RGB", (20, 20))

    path = write_report(tmp_path, cfg, "c", "lc", rows, [], [], crop, crop,
                        {"A1": "o", "A2": "y"}, new_free_rows=rows[1:])
    report = path.read_text()
    additions = report.split("## Free units added by review")[1].split("## Calibration")[0]
    assert "1/2 (50.0%)" in additions
    assert "| A2 | y | 1 | 50.0% |" in additions
    assert "| unsure | — | 1 | 50.0% |" in additions
    assert "| A1 |" not in additions
    assert (path.parent / "new-free-001.jpg").is_file()
    assert shown == ["old", "new1", "new2", "new1", "new2"]
    assert "## Attachment review" not in report
