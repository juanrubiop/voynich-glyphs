"""Reproduce the model target list from source identity and both S1 frames."""

import csv
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import diagnose_box_gaps as diagnostic
from voynich_glyphs.config import Config
from voynich_glyphs.textalign import AlignCosts


def word(index, text):
    return {"word_index": index, "eva_first": text}


def test_parallel_reading_hint_requires_unshifted_context():
    source = [word(i, t) for i, t in enumerate(["a", "?", "c", "extra"])]
    other = [word(i, t) for i, t in enumerate(["a", "@170;", "c"])]
    assert diagnostic.position_hints(source, other) == {1: "@170;"}
    assert diagnostic.position_hints(source, other[1:]) == {}


def test_reverse_alignment_retains_both_sides_of_group():
    costs = AlignCosts(gap=1, group_penalty=.1, max_group=3)
    source = [word(0, "aa"), word(1, "bb"), word(2, "cdef")]
    other = [word(0, "aabb"), word(1, "cd"), word(2, "ef")]
    assert diagnostic.reverse_alignment(source, other, costs) == {0: [0, 1], 1: [2], 2: [2]}


def test_relinked_word_cannot_be_a_new_box(tmp_path, monkeypatch):
    cfg = Config({
        "pilot": [{"folio": "a"}, {"folio": "left", "transcription_folio": "a"}],
        "model_boxes": {"reader_priority": ["IT", "ZL"]},
        "registration": {"boxes": {"link": {"drop_chars": "?"}}},
        "words": {"align": {"gap": 1, "group_penalty": .1, "max_group": 3}},
        "paths": {"registration": "l1", "transcriptions": "trans", "l0_manifest": "l0"},
    }, Path("config"), tmp_path)
    cfg.path_of("transcriptions").mkdir()
    cfg.path_of("registration").mkdir()
    cfg.path_of("l0_manifest").write_bytes(b"fixture")
    lines, words = [], []
    for rd, lid, sequence in [("IT", "a.1", ["x", "?", "z"]), ("ZL", "a.1", ["x", "r", "z"]),
                              ("ZL", "a.2", ["label"])]:
        lines.append(dict(reader=rd, locus_id=lid, locus_type="P0"))
        words.extend(dict(reader=rd, folio="a", locus_id=lid, native_first=t, **word(i, t))
                     for i, t in enumerate(sequence))
    for name, rows in [("lines", lines), ("words", words)]:
        pq.write_table(pa.Table.from_pylist(rows), cfg.path_of("transcriptions") / f"{name}.parquet")

    old = [dict(folio=f, transcription_folio="a", box_index=0, x=1., y=1., w=10., h=10.,
                box_source="fitted", box_text=t, it_locus_id="a.1", it_word_index=i,
                s1_image_id=str(n), config_hash="baseline")
           for n, (f, t, i) in enumerate([("left", "x", 1), ("a", "z", 2)])]
    pq.write_table(pa.Table.from_pylist(old), cfg.path_of("registration") / "boxes.parquet")
    revised = [dict(old[0], it_word_index=0), old[1]]
    snapshot = tmp_path / "relinked.parquet"
    pq.write_table(pa.Table.from_pylist(revised), snapshot)
    inventory = tmp_path / "missing.csv"
    inventory.write_text("build,config_hash,reader,folio,locus_id,word_index,reason\n"
                         "v2,baseline,ZL,a,a.1,0,aligned source word has no linked box\n"
                         "v2,baseline,ZL,a,a.2,0,no registered box linked to locus\n")
    monkeypatch.setattr(diagnostic, "load_boxes", lambda cfg, f: None)
    out = tmp_path / "result"
    diagnostic.diagnose(cfg, cfg, inventory, "v2", out, snapshot, cfg)
    target_file = out / "source_targets.csv"
    prior = target_file.read_bytes()
    with target_file.open() as fh:
        targets = list(csv.DictReader(fh))
    assert {(t["reader"], t["locus_id"], int(t["word_index"])) for t in targets} == {
        ("IT", "a.1", 1), ("ZL", "a.2", 0)}
    assert len(targets) == 4 and {t["frame"] for t in targets} == {"left", "a"}
    assert targets[0]["hint"].endswith("ZL r")
    with (out / "reader_gaps.csv").open() as fh:
        causes = [r["cause"] for r in csv.DictReader(fh)]
    assert causes == ["existing box linked", "no IT transcription at locus"]

    # Adding a downstream pin for this CSV cannot alter its contents.
    pinned = Config({**cfg.data, "source_pin": "new-digest"}, cfg.path, cfg.root)
    diagnostic.diagnose(cfg, pinned, inventory, "v2", out, snapshot, pinned)
    assert target_file.read_bytes() == prior

    # A reviewed non-IT target on a locus with IT must also produce its own search row.
    extra = {"reader": "ZL", "folio": "a", "locus_id": "a.1", "word_index": 1, "hint": "visible second sign"}
    rules = [dict(locus_id="a.1", source_reader="ZL", source_index=1, readers={"ZL": [1]})]
    policy = Config({**cfg.data, "model_fill": {"extra_targets": [extra]},
                     "words": {**cfg["words"], "reviewed_links": rules}}, cfg.path, cfg.root)
    diagnostic.diagnose(cfg, policy, inventory, "v2", out, snapshot, policy)
    with target_file.open() as fh:
        reviewed = [r for r in csv.DictReader(fh) if r["cause"] == "additional word in another reading"]
    assert {(r["frame"], r["hint"]) for r in reviewed} == {("left", extra["hint"]), ("a", extra["hint"])}

    revised[0]["x"] += 1
    pq.write_table(pa.Table.from_pylist(revised), snapshot)
    with pytest.raises(ValueError, match="geometry"):
        diagnostic.diagnose(cfg, cfg, inventory, "v2", out, snapshot, cfg)


def test_focused_sheet_shows_unmarked_strip_and_both_sources():
    import numpy as np

    from scripts.inspect_fill_locus import sheet

    rgb = np.full((100, 150, 3), 255, dtype=np.uint8)
    rgb[38:45, 50:65] = 40
    new = dict(x=50., y=35., w=25., h=15., source_word_index=2, box_text="a", line_id="f.1")
    im = np.asarray(sheet(rgb, [dict(x=38., y=26., w=12., h=8.)], [new], "0", "f.1", 2))
    assert np.any(np.all(im == [26, 149, 191], axis=2))
    assert np.any(np.all(im == [192, 26, 108], axis=2))
    assert np.array_equal(im[25:100], rgb[5:80, 20:105])
    with pytest.raises(ValueError, match="no placed word"):
        sheet(rgb, [], [], "", "f.2", 2)


def test_overlay_unlinked_box_is_a_mismatch(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image

    from voynich_glyphs.config import Config

    rgb = np.full((80, 120, 3), 255, dtype=np.uint8)
    monkeypatch.setattr(diagnostic, "load_s1", lambda cfg, page: rgb)
    cfg = Config({"registration": {"boxes": {"link": {"drop_chars": "?"}}}}, Path("config"), tmp_path)
    boxes = [dict(folio="f", it_locus_id=lid, it_word_index=idx, x=x, y=20., w=25., h=25., box_text=text)
             for lid, idx, x, text in [("f.1", 0, 20., "a"), (None, None, 70., "?")]]
    diagnostic.baseline_overlays(cfg, tmp_path, ["f"], boxes, {("IT", "f.1"): [word(0, "?a")]})
    im = np.asarray(Image.open(tmp_path / "f.jpg"))
    assert im[62, 22, 2] > im[62, 22, 0]
    assert im[62, 72, 0] > im[62, 72, 2]
