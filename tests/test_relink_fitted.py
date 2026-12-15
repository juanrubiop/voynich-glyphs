import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voynich_glyphs.config import Config
from voynich_glyphs.registration.relink import _relink_models, locus_links


def test_reordered_ring_and_paragraph_preserve_original_token_positions():
    loci = {"p": [(0, "aa"), (2, "bb")], "c": [(0, "cc"), (1, "aa"), (2, "dd")]}
    links = locus_links(["aa", "dd", "cc", "aa", "bb"], loci, {"p": "P0", "c": "Cc"}, ["Cc"], {})
    assert links == {0: ("c", 1), 1: ("c", 2), 2: ("c", 0), 3: ("p", 0), 4: ("p", 2)}


def test_repeated_signs_need_evidence_for_order():
    loci = {"a": [(0, "s")], "b": [(0, "l")], "c": [(0, "s")]}
    kinds = dict.fromkeys(loci, "L0")
    with pytest.raises(ValueError, match="ambiguous"):
        locus_links(["s", "l", "s"], loci, kinds, [], {})
    expected = {0: ("a", 0), 1: ("b", 0), 2: ("c", 0)}
    assert locus_links(["s", "l", "s"], loci, kinds, [], {}, ["L0"]) == expected
    assert locus_links(["s", "l", "s"], loci, kinds, [], {0: ("a", 0)}) == expected


def test_incomplete_or_conflicting_cover_fails():
    with pytest.raises(ValueError, match="complete unclaimed"):
        locus_links(["a", "x", "b"], {"p": [(0, "a"), (1, "b")]}, {"p": "P0"}, [], {})
    with pytest.raises(ValueError, match="two IT loci"):
        locus_links(["a"], {"p": [(0, "a")], "q": [(0, "a")]}, {"p": "L0", "q": "L0"}, [], {})


def test_reviewed_model_owner_checks_both_spellings_and_preserves_original_proposal(tmp_path):
    cfg = Config({"registration": {"boxes": {"bridge_reader": "IT"}}, "paths": {"transcriptions": str(tmp_path)}},
                 tmp_path / "cfg", tmp_path)
    old = dict(locus_id="fa.2", word_index=0, text="aa")
    new = dict(locus_id="fa.1", word_index=1, text="bb")
    words = [dict(folio="fa", reader="ZL", locus_id=t["locus_id"], word_index=t["word_index"], eva_first=t["text"])
             for t in (old, new)]
    pq.write_table(pa.Table.from_pylist(words), tmp_path / "words.parquet")
    rule = dict(frame="left", s1_image_id="123", box_source="model", source_config_hash="pin", box_index=9,
                reader="ZL", original=old, reviewed=new)
    original = dict(folio="left", transcription_folio="fa", s1_image_id="123", box_source="model",
                    source_config_hash="pin", box_index=9, line_id="fa.2", source_word_index=0, source_reader="ZL",
                    box_text="aa", x=1., y=2., w=3., h=4., it_locus_id=None, it_word_index=None)
    reviewed = dict(original, line_id="fa.1", source_word_index=1)
    assert _relink_models([original.copy()], cfg, []) == set()
    rows = [original.copy()]
    assert _relink_models(rows, cfg, [rule]) == {("left", "model")}
    assert rows == [reviewed]
    with pytest.raises(ValueError, match="identity or spelling"):
        _relink_models([dict(original, s1_image_id="456")], cfg, [rule])
    with pytest.raises(ValueError, match="differs from the transcription"):
        _relink_models([original.copy()], cfg, [dict(rule, reviewed=dict(new, text="zz"))])
    with pytest.raises(ValueError, match="already has a box"):
        _relink_models([original.copy(), dict(reviewed, folio="right", s1_image_id="456")], cfg, [rule])
