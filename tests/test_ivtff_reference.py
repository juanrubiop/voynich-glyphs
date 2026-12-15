"""Reference tests (M1 acceptance): the parser against IVTT and the bitrans port against bitrans, on the
pinned transcription files, plus the round-trip and cross-check requirements.

Needs the fetched data (``python -m voynich_glyphs.sources``) and the compiled tools
(``python -m voynich_glyphs.ivtff.reftools``); skipped otherwise.
"""

from __future__ import annotations

import itertools
import subprocess
import zipfile
from pathlib import Path

import pytest

from voynich_glyphs.config import Config
from voynich_glyphs.ivtff.bitrans import BitransError, Rules, translate, translate_fragment
from voynich_glyphs.ivtff.ivtt_compat import IvttOptions, render_file
from voynich_glyphs.ivtff.parser import parse

REPO = Path(__file__).resolve().parents[1]
CFG = Config.load(REPO / "configs" / "pilot.yaml")
RAW = CFG.path_of("raw")
BIN = CFG.path_of("tools") / "bin"
TC = CFG["transcription_tables"]
FILES = [RAW / s["key"] for s in TC["readers"]] + [RAW / c["key"] for c in TC["cross_checks"]]
ARCHIVE = RAW / TC["rules_archive"]

pytestmark = pytest.mark.skipif(
    not (all(f.exists() for f in FILES) and ARCHIVE.exists() and (BIN / "ivtt").exists()
         and (BIN / "bitrans").exists()),
    reason="transcription data or compiled reference tools missing",
)

# IVTT option sets covering every token type and selection mechanism the parser handles.
IVTT_SETS = [
    "-x0", "-x1", "-x2", "-x1 -u2", "-x0 -u1", "-x0 -l1", "-x0 -a2", "-x0 -s1", "-x0 -s2", "-x0 -h1",
    "-x0 -h2", "-x1 -s1 -h2", "-x0 -p0", "-x0 -p1", "-x0 -p3", "-x0 -c2", "-c0 -p0", "-c3 -p0",
    "-x0 +@P", "-x0 -@L", "-x0 +@Pt", "-x0 -q1", "-x0 -q2 +@P", "-x0 +LA", "-x0 -LB", "-x0 +H2",
    "-x0 +IH +LB", "-x5 -x1",
]


def _latin(p: Path) -> str:
    return p.read_bytes().decode("latin-1")


@pytest.fixture(scope="module")
def parsed():
    return {f.name: parse(_latin(f)) for f in FILES}


@pytest.mark.parametrize("opts", IVTT_SETS)
@pytest.mark.parametrize("fname", [f.name for f in FILES])
def test_parser_matches_ivtt(parsed, fname, opts):
    args = opts.split()
    ref = subprocess.run([str(BIN / "ivtt"), *args, "-w1", "-b1", "-m2", str(RAW / "transcriptions" / fname)],
                         capture_output=True)
    assert render_file(parsed[fname], IvttOptions.from_args(args)) == ref.stdout.decode("latin-1")


def _rules_names():
    with zipfile.ZipFile(ARCHIVE) as z:
        return sorted(n for n in z.namelist() if n.endswith(".bit"))


@pytest.mark.parametrize("direction", [1, 2])
@pytest.mark.parametrize("rules_name", _rules_names() if ARCHIVE.exists() else [])
def test_bitrans_port_matches_bitrans(tmp_path, rules_name, direction):
    with zipfile.ZipFile(ARCHIVE) as z:
        rules_text = z.read(rules_name).decode("latin-1")
    rf = tmp_path / rules_name
    rf.write_bytes(rules_text.encode("latin-1"))
    for f in FILES:
        out = tmp_path / "out.txt"
        ref = subprocess.run([str(BIN / "bitrans"), f"-{direction}", "-m2", "-f", str(rf), str(f), str(out)],
                             cwd=tmp_path)
        try:
            mine = translate(_latin(f), Rules.parse(rules_text, direction))
        except BitransError:
            assert ref.returncode != 0, f"{rules_name} -{direction} {f.name}: port refused, bitrans did not"
            continue
        assert ref.returncode == 0, f"{rules_name} -{direction} {f.name}: bitrans refused, port did not"
        assert mine == out.read_bytes().decode("latin-1"), f"{rules_name} -{direction} {f.name}"


def _step(name: str, d: int) -> Rules:
    with zipfile.ZipFile(ARCHIVE) as z:
        return Rules.parse(z.read(name).decode("latin-1"), d)


def test_native_steps_round_trip_on_pilot_pages(parsed):
    """Every conversion step applied to a reader's own alphabet round-trips exactly where bitrans claims
    reversibility (bi-directional header and the reverse direction accepted)."""
    pilot = set(CFG.pilot_folios)
    checked = 0
    for spec in TC["readers"]:
        text = _latin(RAW / spec["key"])
        steps = {tuple(chain[0]) for chain in TC["chains"][spec["id"]].values() if chain}
        for name, d in steps:
            fwd_rules = _step(name, d)
            try:
                back_rules = _step(name, 3 - d)
            except BitransError:
                continue  # bitrans itself refuses the reverse: no reversibility claimed
            assert fwd_rules.bidirectional
            back = parse(translate(translate(text, fwd_rules), back_rules))
            orig = parse(text)
            a = {(lc.page, lc.num): lc.text for lc in orig.loci() if lc.page in pilot}
            b = {(lc.page, lc.num): lc.text for lc in back.loci() if lc.page in pilot}
            assert a == b, f"{spec['id']} {name} -{d}"
            checked += 1
    assert checked >= 4


def test_cross_check_rf_eva_file():
    for cc in TC["cross_checks"]:
        src = next(s for s in TC["readers"] if s["id"] == cc["reader"])
        text = _latin(RAW / src["key"])
        for name, d in TC["chains"][cc["reader"]][cc["target"]]:
            text = translate(text, _step(name, d))
        assert text == _latin(RAW / cc["key"])


def test_word_conversion_equals_whole_file_conversion(parsed):
    """The tables convert word by word; this must equal bitrans run over the whole file."""
    pilot = set(CFG.pilot_folios)
    for spec in TC["readers"]:
        text = _latin(RAW / spec["key"])
        native = parse(text)
        for tgt, chain in TC["chains"][spec["id"]].items():
            steps = [_step(n, d) for n, d in chain]
            whole = text
            for r in steps:
                whole = translate(whole, r)
            conv = {(lc.page, lc.num): lc for lc in parse(whole).loci()}
            for loc in native.loci():
                if loc.page not in pilot:
                    continue
                for w, cw in itertools.zip_longest(loc.words(), conv[(loc.page, loc.num)].words()):
                    s = w.render()
                    for r in steps:
                        s = translate_fragment(s, r)[0]
                    assert s == cw.render(), f"{spec['id']} {tgt} {loc.locus_id}"
