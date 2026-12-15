"""Unit tests for the IVTFF parser and the bitrans port (no data files needed).

Examples are taken from the IVTFF format document (issue 2.0.2) and the bitrans manual (v1.5).
"""

from __future__ import annotations

import pytest

from voynich_glyphs.ivtff.bitrans import BitransError, Rules, translate, translate_fragment
from voynich_glyphs.ivtff.convert import split_sta
from voynich_glyphs.ivtff.parser import (
    Alt, Comment, High, IvtffError, Lig, Mark, Plain, RenderOptions, Sep, Tag, parse, render, tokenize,
)

HEADER = "#=IVTFF Eva- 2.0 M 1\n"


# -- tokenizer -------------------------------------------------------------------
def test_tokenize_basic_elements():
    toks = tokenize("<%>fa.k,ar<!odd r>.@221;{cto}[a:o]?<->y<$>")
    assert toks == [
        Mark("para_start"), Plain("f"), Plain("a"), Sep("space"), Plain("k"), Sep("uncertain"),
        Plain("a"), Plain("r"), Comment("odd r"), Sep("space"), High(221),
        Lig((Plain("c"), Plain("t"), Plain("o"))), Alt(((Plain("a"),), (Plain("o"),))), Plain("?"),
        Sep("drawing"), Plain("y"), Mark("para_end"),
    ]


def test_alt_options_may_hold_ligatures_and_high_ascii():
    (alt,) = tokenize("[{cto}:@194;]")
    assert alt == Alt(((Lig((Plain("c"), Plain("t"), Plain("o"))),), (High(194),)))


def test_text_tag_and_misaligned_drawing():
    assert tokenize("<@L=B>a<~>b") == [Tag("L", "B"), Plain("a"), Sep("drawing_misaligned"), Plain("b")]


@pytest.mark.parametrize("bad", ["a[b", "a{b", "a<!x", "a]b", "@12;", "@099;", "[a]", "<#>", "a}b"])
def test_tokenize_rejects_malformed(bad):
    with pytest.raises(IvtffError):
        tokenize(bad)


def test_render_options_mirror_ivtt():
    toks = tokenize("<%>me[a:o]l.{ch}@221;,u<->d<!c><$>")
    assert render(toks) == "<%>me[a:o]l.{ch}@221;,u<->d<!c><$>"
    o = RenderOptions(comments=False, para=False, intrusion="space", alt="first", lig="strip",
                      uncertain="space", space=" ")
    assert render(toks, o) == "meal ch@221; u d"
    assert render(toks, RenderOptions(alt="unreadable", high="byte", comments=False, para=False)) == \
        "me?l.{ch}\xdd,u<->d"


# -- file structure -------------------------------------------------------------------
# Synthetic fixture: invented words in IVTFF layout, not manuscript text.
SAMPLE = "".join(line + "\n" for line in [
    HEADER.rstrip("\n"),
    "#",
    "<f1r>      <! $Q=A $P=A $I=T $L=@ $H=1>",
    "# comment",
    "<f1r.1,@P0>       <%>tabor.kelim.ud<!odd d>.sanet",  # hygiene: allow (synthetic fixture)
    "<f1r.2,+P0>       <@L=A>miro.dakel.os,e. /",  # hygiene: allow (synthetic fixture)
    "/ lumo<$>",
    "<f1r.3,@Lz>       pelo",  # hygiene: allow (synthetic fixture)
    "<f1v>      <! $Q=A $P=B $L=B>",
    "<f1v.1,@P0>       <%>nobal<$>",  # hygiene: allow (synthetic fixture)
])


def test_parse_structure_variables_tags_and_continuation():
    f = parse(SAMPLE)
    assert f.alphabet == "Eva-" and f.format_version == "2.0" and f.origin == "M"
    assert [p.name for p in f.pages] == ["f1r", "f1v"]
    l1, l2, l3 = f.page("f1r").loci
    assert l1.locus_id == "f1r.1" and l1.locator == "@" and l1.ltype == "P0" and l1.para_start
    # $L=@ is unset until a text tag sets it; the tag applies from its own line onwards.
    assert "L" not in l1.variables and l2.variables["L"] == "A" and l3.variables["L"] == "A"
    # A continuation line adds no word space: whitespace has no meaning in IVTFF.
    assert l2.text == "<@L=A>miro.dakel.os,e.lumo<$>" and l2.para_end and l2.line_no == 6
    assert [w.render() for w in l2.words()] == ["miro", "dakel", "os", "e", "lumo"]
    assert f.page("f1v").loci[0].variables == {"Q": "A", "P": "B", "L": "B"}


def test_words_separators_and_comments():
    f = parse(SAMPLE)
    ws = f.page("f1r").loci[0].words()
    assert [(w.render(), w.sep_before, w.sep_after) for w in ws] == [
        ("tabor", "line_start", "space"), ("kelim", "space", "space"), ("ud", "space", "space"),
        ("sanet", "space", "line_end")]
    assert ws[2].comments == ("odd d",)


def test_word_flags():
    (loc,) = parse(HEADER + "<f1r>\n<f1r.1,@P0> m[e:o]l.d?r.{ct}a.@192;u\n").loci()
    a, b, c, d = loc.words()
    assert a.has_alt and not a.has_unreadable and b.has_unreadable and c.has_lig and d.has_high


def test_parse_rejects_locus_on_wrong_page_and_bad_lines():
    with pytest.raises(IvtffError):
        parse(HEADER + "<f1r>\n<f1v.1,@P0> a\n")
    with pytest.raises(IvtffError):
        parse(HEADER + "<f1r>\nplain text\n")
    with pytest.raises(IvtffError):
        parse("no header\n")


# -- bitrans port: manual examples -------------------------------------------------------------------
def test_bitrans_simple_and_greedy():
    assert translate("Eamon is twenty-three years old\n", Rules.parse("##BIT1\nea   Q\nee   Q\n")) == \
        "Eamon is twenty-thrQ yQrs old\n"
    r = Rules.parse("##BIT\ne     1\nee    2\neee 3\n")
    assert translate("aaa be cee ede eee fef eeee\n", r) == "aaa b1 c2 1d1 3 f1f 31\n"
    assert translate("aaa b1 c2 1d1 3 f1f\n", Rules.parse("##BIT\ne     1\nee    2\neee 3\n", 2)) == \
        "aaa be cee ede eee fef\n"


def test_bitrans_unicode_and_context():
    r = Rules.parse("##BIT\nAe    &00C4;\nae    &00E4;\nOe    &00D6;\noe    &00F6;\nUe    &00DC;\nue    &00FC;\n")
    out = translate("Oetzi hat oefters ueble Traeume\n", r)
    assert out.encode("latin-1").decode("utf-8") == "Ötzi hat öfters üble Träume\n"
    ctx = Rules.parse("##BIT\n #9     #con\n9#    us#\n")
    assert translate("Equ9 me9 9stipat9 est et incontinens\n", ctx) == "Equus meus constipatus est et incontinens\n"
    back = Rules.parse("##BIT\n #9     #con\n9#    us#\n", 2)
    assert translate("Equus meus constipatus est et incontinens\n", back) == "Equ9 me9 9stipat9 est et incontinens\n"


def test_bitrans_homophonic_generator_matches_manual():
    rules = Rules.parse("##BIT\nA a b\nB c d             e       f\nC g h             i\nD j k\nE l m             n       o\n")
    out = translate("ABBA CD DECA BEDD ACCA BEDA\n" * 4, rules)
    assert out.splitlines() == [
        "afdb gj klhb cmjk bhib coja", "bdca ij jnha fmkj bggb elka",
        "bdfb ij klia dljj biga flja", "acfb ik klha fmkj bgia cljb"]


def test_bitrans_blocker_direction_and_conflicts():
    assert translate("ABC\n", Rules.parse("##BIT\nAB x\n------\nBC y\n")) == "xC\n"
    assert translate("eeee\n", Rules.parse("##BIT\ne     1\nee    2\n------\neee 3\n")) == "22\n"
    with pytest.raises(BitransError):
        Rules.parse("##BIT1\nea Q\nee Q\n", 2)
    with pytest.raises(BitransError):
        Rules.parse("##BIT\nea Q\nee Q\n", 2)  # many-to-one: refused in reverse
    with pytest.raises(BitransError):
        Rules.parse("no header\n")


def test_bitrans_ivtff_comments_alphabet_code_and_fragments():
    rules = Rules.parse("##BIT  STA1 Eva-\n#=~\n<(comment)>\n#(comment) \nA1  o\nA2  y\n")
    src = "#=IVTFF STA1 2.0 M 1\n# A1 stays\n<f1r>\n<f1r.1,@P0>      A1A2.A2<!A1>,A1\n"
    out = translate(src, rules)
    assert out == "#=IVTFF Eva- 2.0 M 1\n# A1 stays\n<f1r>\n<f1r.1,@P0>      oy.y<!A1>,o\n"
    # A word may start with a full-line comment marker (v101 uses '#'): fragments are never whole lines.
    v101 = Rules.parse("##BIT  STA1 v101\n#=~\n<(comment)>\n#(comment) \nLf  #\n", 2)
    assert translate_fragment("#o", v101) == ("Lfo", "o")


def test_split_sta():
    assert split_sta("A1Q2?Z1x", "[A-Z][0-9a-z]", "?") == (["A1", "Q2", "?", "Z1"], "x")
