"""Model registration stays keyed to transcription tokens when their neighbors are missing."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voynich_glyphs.config import Config, deep_merge
from voynich_glyphs.qa import index
from voynich_glyphs.qa.__main__ import _registration_overlays
from voynich_glyphs.registration import qa
from voynich_glyphs.registration.model_geometry import Placement
from voynich_glyphs.registration.model_tables import Target, load_targets, make_page, write_page
from voynich_glyphs.words import build


@pytest.fixture
def config(tmp_path):
    base = Config.load(Path(__file__).resolve().parents[1] / "configs/pilot.yaml")
    paths = {k: str(tmp_path / k) for k in ("registration", "qa", "transcriptions")}
    return replace(base, data=deep_merge(base.data, {
        "paths": paths, "model_boxes": {"reader_priority": ["IT", "ZL", "RF", "GC"]},
    }))


def test_selects_reader_per_locus_and_preserves_indices(config):
    tdir = config.path_of("transcriptions")
    tdir.mkdir()
    lines, words = [], []
    for num, reader, locus_type, tokens in [(2, "ZL", "Cc", ["a", "b"]), (1, "ZL", "P0", ["xx"]),
                                            (2, "RF", "Cc", ["a"]), (1, "IT", "Pc", ["x", "x"])]:
        key = {"folio": "fa", "locus_id": f"fa.{num}", "reader": reader}
        lines.append(dict(key, locus_num=num, locus_type=locus_type,
                          comments=["09:30"] if (num, reader) == (2, "ZL") else []))
        words.extend(dict(key, word_index=i, eva_first=word, sep_before="line_start" if i == 0 else "drawing")
                     for i, word in enumerate(tokens))
    pq.write_table(pa.Table.from_pylist(lines), tdir / "lines.parquet")
    pq.write_table(pa.Table.from_pylist(words[::-1]), tdir / "words.parquet")
    assert load_targets(config, "fa") == [
        Target(0, "fa.1", 0, "Pc", "x", "IT", "line_start"),
        Target(1, "fa.1", 1, "Pc", "x", "IT", "drawing"),
        Target(2, "fa.2", 0, "Cc", "a", "ZL", "line_start", "09:30"),
        Target(3, "fa.2", 1, "Cc", "b", "ZL", "drawing", "09:30"),
    ]
    limited = replace(config, data=deep_merge(config.data, {"model_boxes": {"clock_hint_types": {"fa": ["Ca"]}}}))
    assert all(t.clock_hint is None for t in load_targets(limited, "fa"))


def _page(config, folio, positions):
    rgb = np.full((100, 110, 3), 255, np.uint8)
    targets = [Target(i, f"{folio}.1", i, "P0", f"word{i}", "IT") for i in range(3)]
    placements = {}
    for i in positions:
        x = i * 30 + 5
        rgb[50:58, x:x + 8, :] = 0
        placements[i] = Placement((x - 1, 49, x + 8, 59), (x, 50, x + 8, 58), 2, 0.9)
    return make_page(config, folio, rgb, targets, placements, "codex_exec:test")


def test_atomic_page_updates_and_compatible_l1_rows(config):
    l1 = config.path_of("registration")
    # Exercise the real workspace layout, where data is reached through a symlink.
    actual = l1.parent / "actual"
    actual.mkdir()
    l1.symlink_to(actual)
    write_page(config, _page(config, "fa", [0, 1]))
    write_page(config, _page(config, "fb", [0]))
    write_page(config, _page(config, "fa", [0, 2]))
    pages = pq.read_table(l1 / "box_pages.parquet").to_pylist()
    assert [(p["folio"], p["n_targets"], p["n_boxes"]) for p in pages] == [("fa", 3, 2), ("fb", 3, 1)]
    assert all(p["model"] == "codex_exec:test" and p["box_source"] == "vision_model" for p in pages)
    boxes = pq.read_table(l1 / "boxes.parquet").to_pylist()
    assert [(b["folio"], b["box_index"], b["it_word_index"]) for b in boxes] == [
        ("fa", 0, 0), ("fa", 2, 2), ("fb", 0, 0)]
    assert (boxes[0]["frame_x"], boxes[0]["x"], boxes[0]["w"], boxes[0]["h"], boxes[0]["votes"]) == (4, 5, 8, 8, 2)
    lines = pq.read_table(l1 / "box_lines.parquet").to_pylist()
    assert all(r["config_hash"] == config.hash for r in pages + lines + boxes)
    assert (config.path_of("qa") / "registration/fa_boxes.jpg").is_file()
    # Inject a failure writing the last table; verify the previous publication survived.
    prev = (l1 / "boxes.parquet").resolve()
    broken = _page(config, "fa", [2])
    del broken.box_rows[0]["votes"]
    with pytest.raises(ValueError, match="missing"):
        write_page(config, broken)
    assert (l1 / "boxes.parquet").resolve() == prev
    assert pq.read_table(l1 / "box_pages.parquet").to_pylist() == pages


def test_new_config_selects_its_own_page_set(config):
    other = replace(config, data=deep_merge(config.data, {"model_boxes": {"reader_priority": ["ZL"]}}))
    name = config.path_of("registration") / "box_pages.parquet"
    write_page(config, _page(config, "fa", []))
    report = qa.report(config).read_text()
    assert "| fa | codex_exec:test | 3 | 0 | 3 | 0 | n/a | n/a |" in report
    assert "model consensus" in report and "no contrast" not in report
    write_page(other, _page(other, "fb", [0]))
    assert [r["folio"] for r in pq.read_table(name).to_pylist()] == ["fb"]
    write_page(config, _page(config, "fc", [0]))
    assert [r["folio"] for r in pq.read_table(name).to_pylist()] == ["fa", "fc"]


def test_fallback_reader_flows_through_l2_in_transcription_order(config, monkeypatch):
    # The second word is physically to the left (e.g. on a ring).
    rgb = np.full((100, 100, 3), 255, np.uint8)
    rgb[50:58, 60:68] = rgb[50:58, 30:38] = 0
    lid = "fa.1"
    targets = [Target(i, lid, i, "Cc", token, "ZL") for i, token in enumerate(["abc", "xyz"])]
    placements = {i: Placement((x, 50, x + 8, 58), (x, 50, x + 8, 58), 3, 1.)
                  for i, x in enumerate([60, 30])}
    page = make_page(config, "fa", rgb, targets, placements, "codex_exec:test")
    assert page.page_row["n_linked"] == 0
    words = {(rd, lid): [{"eva_first": t.text, "native": t.text, "word_index": t.word_index, "sep_after": "space"}
                         for t in targets] for rd in ("ZL", "RF")}
    lines = {("ZL", lid): {"locus_type": "Cc"}}
    monkeypatch.setattr(build, "load_s1", lambda *_: rgb)
    rows, _, _ = build.build_page(config, "fa", page.box_rows, words, lines)
    assert [r["order_in_line"] for r in rows] == [0, 1]
    assert [r["rf_words"] for r in rows] == [["abc"], ["xyz"]]
    for row in rows:
        assert row["it_locus_id"] is row["it_word_index"] is row["it_word"] is None
        assert row["locus_type"] == "Cc" and row["line_id"] == lid
        assert row["zl_alignment"] == row["rf_alignment"] == "1:1"
        assert row["gc_alignment"] == "unmatched"


def test_l7_partial_registration_tables(config, tmp_path, monkeypatch):
    from voynich_glyphs.registration import run_boxes, run_s2

    paths = {key: str(tmp_path / key) for _, key, _ in index.LAYER_TABLES}
    cfg = replace(config, data=deep_merge(config.data, {
        "paths": paths, "pilot": [{"folio": "fa", "s2": True}, {"folio": "fb", "s2": True}],
    }))
    write_page(cfg, _page(cfg, "fa", []))
    report = index.write(cfg).read_text()
    assert "| fa | - | - | - | 0 | 1.000 | - | - | 0 |" in report
    drawn = []

    def draw(kind, folio):
        drawn.append((kind, folio))
        return np.zeros((10, 10, 3), np.uint8)

    monkeypatch.setattr(run_boxes, "overlay_from_tables", lambda cfg, f: draw("boxes", f))
    monkeypatch.setattr(run_s2, "overlay_from_tables", lambda cfg, f: draw("s2", f))
    _registration_overlays(cfg)
    assert drawn == [("boxes", "fa")]
    drawn.clear()
    pq.write_table(pa.table({"folio": ["fb"]}), cfg.path_of("registration") / "s2_pages.parquet")
    _registration_overlays(cfg)
    assert drawn == [("boxes", "fa"), ("s2", "fb")]


def test_nullable_model_columns_keep_fitted_it_link(config, monkeypatch):
    page = _page(config, "fa", [0])
    box = dict(page.box_rows[0], source_reader=None, source_word_index=None)
    lid = box["it_locus_id"]
    token = {"eva_first": "abc", "native": "abc", "word_index": 0, "sep_after": "space"}
    words = {(rd, lid): [token] for rd in ("IT", "RF")}
    rgb = np.full((100, 110, 3), 255, np.uint8)
    rgb[50:58, 5:13] = 0
    monkeypatch.setattr(build, "load_s1", lambda *_: rgb)
    rows, _, _ = build.build_page(config, "fa", [box], words, {})
    assert rows[0]["it_word"] == "abc"
    assert rows[0]["rf_alignment"] == "1:1"
    assert rows[0]["rf_word_indices"] == [0]


def test_supplement_shares_a_fitted_locus_and_carries_row_provenance(config, monkeypatch):
    cfg = replace(config, data=deep_merge(config.data, {
        "registration": {"assembly": {"additional_box_sources": ["model_fill"]}},
    }))
    page = _page(cfg, "fa", [0, 1, 2])
    start, fill, end = page.box_rows
    for row in (start, end):
        row.update(source_reader=None, source_word_index=None, box_source="fitted")
    fill.update(box_index=3, box_source="model_fill")
    lid = start["line_id"]
    tokens = [dict(eva_first=r["box_text"], native=r["box_text"], word_index=r["it_word_index"],
                   sep_after="space") for r in page.box_rows]
    monkeypatch.setattr(build, "load_s1", lambda *_: np.zeros((100, 110, 3), np.uint8))
    rows, _, _ = build.build_page(cfg, "fa", [start, end, fill], {("IT", lid): tokens, ("RF", lid): tokens}, {})
    assert [(r["order_in_line"], r["rf_word_indices"], r["box_source"]) for r in rows] == [
        (0, [0], "fitted"), (2, [2], "fitted"), (1, [1], "model_fill"),
    ]


def test_reviewed_readers_reserve_the_second_shape_and_order_mixed_source_rows(config, monkeypatch):
    lid = "fa.1"
    rules = [dict(locus_id=lid, source_reader=src, source_index=0, readers={"ZL": [i], "RF": [i]})
             for src, i in [("IT", 1), ("ZL", 0)]]
    rules[1]["readers"]["GC"] = []  # This reader did not record the supplemental shape.
    cfg = replace(config, data=deep_merge(config.data, {
        "registration": {"assembly": {"additional_box_sources": ["fill"]}},
        "words": {"reviewed_links": rules},
    }))
    fit, fill = _page(cfg, "fa", [0, 1]).box_rows
    fit.update(box_source="fitted", source_reader=None, source_word_index=None)
    fill.update(box_source="fill", source_reader="ZL", source_word_index=0, it_locus_id=None, it_word_index=None)
    common = dict(eva_first="vab", native="vab", locus_id=lid, sep_after="space")
    words = {(rd, lid): [dict(common, reader=rd, word_index=i) for i in range(count)]
             for rd, count in [("IT", 1), ("ZL", 2), ("GC", 1), ("RF", 2)]}
    monkeypatch.setattr(build, "load_s1", lambda *_: np.zeros((100, 110, 3), np.uint8))
    rows, _, _ = build.build_page(cfg, "fa", [fit, fill], words, {})
    assert [(r["order_in_line"], r["zl_word_indices"], r["rf_word_indices"], r["gc_word_indices"])
            for r in rows] == [(1, [1], [1], [0]), (0, [0], [0], [])]
