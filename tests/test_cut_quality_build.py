import pytest

from scripts.audit_cut_quality import pixel_partition
from scripts.build_cut_quality import changed_words


def test_free_conservation_compares_coordinates_and_duplicate_ownership():
    original = dict(region_x0=10, region_y0=30, region_h=1, region_w=3, area=2, rle=[0, 1, 1, 1])
    left = dict(original, region_w=1, area=1, rle=[0, 1])
    right = dict(left, region_x0=12)
    assert pixel_partition([original], [left, right]) == 2
    with pytest.raises(ValueError, match="changed S1"):
        pixel_partition([original], [left, dict(right, region_x0=11)])
    with pytest.raises(ValueError, match="duplicate pixel"):
        pixel_partition([original], [left, right, right])


def test_refit_requires_same_reader_identity_at_each_position():
    u = dict(word_id="w", method="RF", position=0, reader_word_index=0, label="A1", unit_id="old",
             region_x0=0, region_y0=0, region_w=1, region_h=1, rle=[0, 1], area=1)
    assert changed_words([u], [u]) == set()
    assert changed_words([u], [dict(u, unit_id="new")]) == {"w"}
    with pytest.raises(ValueError, match="identity"):
        changed_words([u], [dict(u, reader_word_index=1)])


def test_side_tables_replace_one_generation_and_leave_qa_in_place(tmp_path):
    from scripts.build_cut_quality import activate
    qa = tmp_path / "l10/qa"
    qa.mkdir(parents=True)
    (qa / "result").write_text("original")
    for run in ("first", "second"):
        stage = tmp_path / (".cut-tables-" + run)
        for name in ("l10/units", "l5/words"):
            path = stage / name
            path.parent.mkdir(parents=True)
            path.write_text(run)
        activate(tmp_path, stage)
        assert (tmp_path / ".cut-current").resolve() == stage
        assert (tmp_path / "l10/units").read_text() == (tmp_path / "l5/words").read_text() == run
    assert (qa / "result").read_text() == "original"
    assert not (tmp_path / ".cut-tables-first").exists()
