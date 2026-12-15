"""Build the unified line and word tables of the readers for the pilot pages (M1)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from voynich_glyphs.config import Config
from voynich_glyphs.ivtff.convert import Chain, RuleArchive, Step, residue_without_markup, split_sta
from voynich_glyphs.ivtff.parser import HIGH_RE, Comment, IvtffError, IvtffFile, RenderOptions, parse, render, tokenize
from voynich_glyphs.schema import load_schema, write_parquet
from voynich_glyphs.sources.http import sha256_file

log = logging.getLogger(__name__)

LAYER = "transcriptions"
PAGE_VARS = {"Q": "quire", "P": "page_in_quire", "F": "folio_in_quire", "B": "bifolio", "I": "illustration",
             "L": "language", "H": "hand", "C": "currier_hand", "X": "extraneous"}
# Text of a line without annotations; separators and markup as written.
LINE_VIEW = RenderOptions(comments=False, tags=False, para=False)
# Word with full markup, and the reduced "first reading" view.
WORD_VIEW = RenderOptions(comments=False, tags=False, para=False)
FIRST_VIEW = RenderOptions(comments=False, tags=False, para=False, alt="first", lig="strip")


class L0Mismatch(RuntimeError):
    pass


@dataclass
class ReaderData:
    reader: str
    key: str
    sha256: str
    native: IvtffFile
    converted: dict[str, IvtffFile]   # target -> parsed whole-file conversion
    chains: dict[str, Chain]


def _l0_sha(cfg: Config) -> dict[str, str]:
    t = pq.read_table(cfg.path_of("l0_manifest"), columns=["key", "sha256"]).to_pylist()
    return {r["key"]: r["sha256"] for r in t}


def _checked(cfg: Config, l0: dict[str, str], key: str) -> tuple[Path, str]:
    path = cfg.path_of("raw") / key
    if key not in l0:
        raise L0Mismatch(f"{key} is not in the L0 manifest")
    sha = sha256_file(path)
    if sha != l0[key]:
        raise L0Mismatch(f"{key}: sha256 {sha} does not match L0 {l0[key]}")
    return path, sha


def _word_rows(reader: str, loc, chains: dict[str, Chain], tc: dict, eva_chars: frozenset[str],
               version: str, chash: str) -> list[dict]:
    rows = []
    markup = tc["markup_chars"]
    for w in loc.words():
        native = w.render(WORD_VIEW)
        out = {}
        for tgt, chain in chains.items():
            text, _ = chain.fragment(native)
            try:
                first = render(tokenize(text), FIRST_VIEW)
            except IvtffError:
                first = text
            out[tgt] = (text, first)
        glyphs, _ = split_sta(out["sta"][1], tc["sta_glyph_regex"], tc["unreadable"])
        sta_res = _sta_leftover(out["sta"][0], tc)
        eva_res = _eva_leftover(out["eva"][0], eva_chars, tc)
        rows.append({
            "reader": reader, "folio": loc.page, "locus_num": loc.num, "locus_id": loc.locus_id,
            "word_index": w.index, "sep_before": w.sep_before, "sep_after": w.sep_after,
            "native": native, "native_first": w.render(FIRST_VIEW),
            "eva": out["eva"][0], "eva_first": out["eva"][1],
            "sta": out["sta"][0], "sta_first": out["sta"][1], "sta_glyphs": glyphs,
            "has_alt": w.has_alt, "has_unreadable": w.has_unreadable or _sta_unreadable(out["sta"][0], tc),
            "has_ligature": w.has_lig,
            "has_high_ascii": w.has_high,
            "eva_residue": eva_res, "sta_residue": sta_res, "comments": list(w.comments),
            "layer_version": version, "config_hash": chash,
        })
    return rows


def _sta_leftover(text: str, tc: dict) -> str:
    """Characters of an STA text (markup removed) that are not STA codes."""
    return split_sta(residue_without_markup(text, tc["markup_chars"]), tc["sta_glyph_regex"], tc["unreadable"])[1]


def _sta_unreadable(text: str, tc: dict) -> bool:
    """True when an STA word (any alternative) holds an unreadable marker or a code of the unreadable family."""
    codes, _ = split_sta(residue_without_markup(text, tc["markup_chars"]), tc["sta_glyph_regex"], tc["unreadable"])
    return any(c == tc["unreadable"] or c[0] == tc["unreadable_sta_family"] for c in codes)


def _eva_charset(step: Step) -> frozenset[str]:
    """Characters of the Eva tokens on the input side of an Eva-to-STA step, @nnn; codes removed."""
    return frozenset(c for r in step.rules.rules for c in HIGH_RE.sub("", r.source))


def _eva_leftover(text: str, eva_chars: frozenset[str], tc: dict) -> str:
    """Characters of an Eva text (markup and @nnn; codes removed) that are not Eva characters."""
    return "".join(c for c in residue_without_markup(HIGH_RE.sub("", text), tc["markup_chars"])
                   if c not in eva_chars)


def load_reader(cfg: Config, l0: dict[str, str], archive: RuleArchive, spec: dict) -> ReaderData:
    tc = cfg["transcription_tables"]
    path, sha = _checked(cfg, l0, spec["key"])
    text = path.read_bytes().decode("latin-1")
    native = parse(text)
    chains, converted = {}, {}
    for tgt, alpha in tc["targets"].items():
        chain = Chain.build(archive, tc["chains"][spec["id"]][tgt], native.alphabet, alpha)
        chains[tgt] = chain
        converted[tgt] = parse(chain.file_text(text)) if chain.steps else native
    return ReaderData(spec["id"], spec["key"], sha, native, converted, chains)


def round_trips(cfg: Config, l0: dict[str, str], archive: RuleArchive, pilot: set[str]) -> list[dict]:
    """For every chain step, translate forward and back with the same rules file and compare with the
    step's input. ``claimed`` follows bitrans: the header marks the rules bi-directional and bitrans accepts
    the reverse direction (it refuses rules with many-to-one entries in that direction)."""
    from voynich_glyphs.ivtff.bitrans import BitransError, Rules, translate

    tc = cfg["transcription_tables"]
    out = []
    for spec in tc["readers"]:
        path, _ = _checked(cfg, l0, spec["key"])
        native_text = path.read_bytes().decode("latin-1")
        for tgt, chain_spec in tc["chains"][spec["id"]].items():
            text = native_text
            for name, d in chain_spec:
                step = archive.step(name, int(d))
                fwd = translate(text, step.rules)
                rec = {"reader": spec["id"], "target": tgt, "rules": name, "direction": int(d),
                       "from": step.alpha_in, "to": step.alpha_out, "header_bidirectional": step.rules.bidirectional}
                try:
                    back = translate(fwd, Rules.parse(archive.text(name), 3 - int(d)))
                    rec["reverse_error"] = None
                except BitransError as exc:
                    back, rec["reverse_error"] = None, str(exc)
                rec["claimed"] = step.rules.bidirectional and rec["reverse_error"] is None
                if back is not None:
                    a, b = parse(text), parse(back)
                    la = {(lc.page, lc.num): lc.text for lc in a.loci()}
                    lb = {(lc.page, lc.num): lc.text for lc in b.loci()}
                    rec["differing_lines_file"] = sum(1 for x, y in zip(text.split("\n"), back.split("\n")) if x != y)
                    rec["differing_loci_pilot"] = sorted(f"{k[0]}.{k[1]}" for k in la
                                                         if k[0] in pilot and la[k] != lb.get(k))
                out.append(rec)
                text = fwd
    return out


def build(cfg: Config) -> dict:
    tc = cfg["transcription_tables"]
    version, chash = cfg.layer_version(LAYER), cfg.hash
    l0 = _l0_sha(cfg)
    archive_path, archive_sha = _checked(cfg, l0, tc["rules_archive"])
    archive = RuleArchive(archive_path)
    eva_chars = _eva_charset(archive.step(*tc["eva_check"]))
    pilot = set(cfg.pilot_folios)

    line_rows, word_rows = [], []
    meta: dict = {"layer_version": version, "config_hash": chash, "rules_archive_sha256": archive_sha,
                  "readers": {}, "word_line_mismatches": {}, "missing_pages": {}}
    for spec in tc["readers"]:
        rd = load_reader(cfg, l0, archive, spec)
        conv_loci = {t: {(lc.page, lc.num): lc for lc in f.loci()} for t, f in rd.converted.items()}
        mismatches = 0
        present = set()
        for page in rd.native.pages:
            if page.name not in pilot:
                continue
            present.add(page.name)
            for loc in page.loci:
                conv = {t: conv_loci[t][(loc.page, loc.num)] for t in conv_loci}
                v = loc.variables
                line_rows.append({
                    "reader": rd.reader, "alphabet": rd.native.alphabet, "source_key": rd.key,
                    "source_sha256": rd.sha256, "file_header": rd.native.header,
                    "folio": loc.page, "locus_num": loc.num, "locus_id": loc.locus_id,
                    "locator": loc.locator, "locus_type": loc.ltype, "transcriber": loc.transcriber,
                    "para_start": loc.para_start, "para_end": loc.para_end,
                    **{col: v.get(var) for var, col in PAGE_VARS.items()},
                    "variables_json": json.dumps(v, sort_keys=True),
                    "comments": [t.text for t in loc.tokens if isinstance(t, Comment)],
                    "text_raw": loc.text, "native": loc.render(LINE_VIEW),
                    "eva": conv["eva"].render(LINE_VIEW), "sta": conv["sta"].render(LINE_VIEW),
                    "n_words": len(loc.words()), "file_line": loc.line_no,
                    "layer_version": version, "config_hash": chash,
                })
                wrows = _word_rows(rd.reader, loc, rd.chains, tc, eva_chars, version, chash)
                # Per-word conversion must agree with bitrans run over the whole file.
                for t in ("eva", "sta"):
                    whole = [w.render(WORD_VIEW) for w in conv[t].words()]
                    if whole != [r[t] for r in wrows]:
                        mismatches += 1
                word_rows.extend(wrows)
        meta["word_line_mismatches"][rd.reader] = mismatches
        meta["missing_pages"][rd.reader] = sorted(pilot - present)
        meta["readers"][rd.reader] = {
            "key": rd.key, "sha256": rd.sha256, "header": rd.native.header,
            "whitespace_loci": rd.native.whitespace_in_text,
            "chains": {t: [{"rules": s.rules_file, "direction": s.direction, "sha256": s.sha256,
                            "from": s.alpha_in, "to": s.alpha_out} for s in c.steps]
                       for t, c in rd.chains.items()},
        }

    meta["round_trips"] = round_trips(cfg, l0, archive, pilot)

    # Cross-checks: a chain must reproduce an independently published file.
    meta["cross_checks"] = []
    for cc in tc.get("cross_checks", []):
        path, sha = _checked(cfg, l0, cc["key"])
        src = next(s for s in tc["readers"] if s["id"] == cc["reader"])
        rd = load_reader(cfg, l0, archive, src)
        mine = rd.chains[cc["target"]].file_text(
            (cfg.path_of("raw") / src["key"]).read_bytes().decode("latin-1"))
        ref = path.read_bytes().decode("latin-1")
        diff = sum(1 for a, b in zip(mine.split("\n"), ref.split("\n")) if a != b)
        meta["cross_checks"].append({**cc, "sha256": sha, "identical": mine == ref, "differing_lines": diff})

    out = cfg.path_of("transcriptions")
    sdir = cfg.path_of("schemas")
    lschema, _ = load_schema(sdir / "transcription_lines.v1.json")
    wschema, _ = load_schema(sdir / "transcription_words.v1.json")
    write_parquet(line_rows, lschema, out / "lines.parquet")
    write_parquet(word_rows, wschema, out / "words.parquet")
    meta["rows"] = {"lines": len(line_rows), "words": len(word_rows)}
    (out / "run.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log.info("transcription tables: %d lines, %d words -> %s", len(line_rows), len(word_rows), out)
    return meta
