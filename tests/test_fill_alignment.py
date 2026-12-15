import pytest

from voynich_glyphs.textalign import AlignCosts
from voynich_glyphs.words.build import align_locus


ORIGINAL = {"gap": 0.7, "group_penalty": 0.15, "max_group": 3}
FILL = dict(ORIGINAL, repair_gaps={"gap": 1.0, "group_penalty": 0.15, "max_group": 4})


def mapping(source, reader, costs=FILL):
    a, b = [[{"word_index": n, "eva_first": text} for n, text in enumerate(tokens)]
            for tokens in (source, reader)]
    return {i: (indices, kind) for i, (indices, kind, _) in align_locus(a, b, AlignCosts.from_cfg(costs)).items()}


def test_repairs_a_terminal_skip_without_realigning_its_neighbours():
    a, b = ["left", "abcabcaa", "z"], ["left", "abcabcaa", "@199;"]
    assert mapping(a, b, ORIGINAL)[2][0] == [1]
    assert mapping(a, b) == {i: ([i], "1:1") for i in range(3)}


def test_four_way_reader_split_requires_textual_support():
    a, b = ["start", "xyqxyjkxn"], ["start", "xyq", "xy", "jk", "x@190;"]
    assert mapping(a, b)[1] == ([1, 2, 3, 4], "split")
    # An insertion between matched strings has no source token to claim.
    a, b = ["start", "abcadf", "end"], ["start", "abca@190;f", "abcadf", "end"]
    assert mapping(a, b)[1] == ([2], "1:1")


def test_extended_signs_between_matching_anchors_keep_their_indices():
    a, b = ["a", "?", "?", "b", "c", "?", "z"], ["a", "@190;", "@191;", "b", "X", "@192;", "z"]
    assert mapping(a, b, ORIGINAL) != mapping(a, b)
    assert mapping(a, b) == {i: ([i], "1:1") for i in range(len(a))}


def test_crossing_word_boundaries_leave_an_unresolved_skip():
    assert mapping(["vaprx", "fq"], ["v", "aprxjq"]) == {0: ([1], "merge"), 1: ([1], "merge")}


def test_reviewed_crossing_boundaries_create_one_joint_task_key():
    def tokens(rd, words):
        return [dict(eva_first=w, reader=rd, locus_id="f.2", word_index=i) for i, w in enumerate(words)]
    source = tokens("IT", ["vaprx", "fq"])
    reader = tokens("ZL", ["v", "aprxjq"])
    groups = [dict(locus_id="f.2", source_reader="IT", source_indices=[0, 1], readers={"ZL": [0, 1]})]
    rows = align_locus(source, reader, AlignCosts.from_cfg(FILL), reviewed_groups=groups)
    assert rows[0] == rows[1] and rows[0][:2] == ([0, 1], "merge")
    with pytest.raises(ValueError, match="crosses the configured"):
        align_locus(tokens("IT", ["prefix", "vaprx", "fq"]), tokens("ZL", ["prefix", "v", "aprxjq"]),
                    AlignCosts.from_cfg(FILL),
                    reviewed_groups=[dict(groups[0], source_indices=[1, 2], readers={"ZL": [1, 2]})])
