"""QA report for the transcription tables (Markdown). The figures are counts and agreement proxies
between readers; no reader is treated as correct."""

from __future__ import annotations

import collections
import itertools
import json
from pathlib import Path

import pyarrow.parquet as pq

from voynich_glyphs.config import Config


def _pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f}%" if b else "n/a"


def report(cfg: Config) -> Path:
    tdir = cfg.path_of("transcriptions")
    meta = json.loads((tdir / "run.json").read_text(encoding="utf-8"))
    lines = pq.read_table(tdir / "lines.parquet").to_pylist()
    words = pq.read_table(tdir / "words.parquet").to_pylist()
    readers = [s["id"] for s in cfg["transcription_tables"]["readers"]]
    pilot = cfg.pilot_folios
    out: list[str] = []
    w = out.append
    w("# Transcription tables: QA report")
    w("")
    w(f"Layer version {meta['layer_version']}, config hash `{meta['config_hash']}`. "
      f"{meta['rows']['lines']} line rows, {meta['rows']['words']} word rows. "
      "All figures below are counts or agreement between readers, not measures of correctness.")
    w("")
    w("## Sources and conversion chains")
    w("")
    for r, info in meta["readers"].items():
        chains = "; ".join(f"{t}: " + (" > ".join(f"{s['rules']} -{s['direction']}" for s in c) or "native")
                           for t, c in info["chains"].items())
        w(f"- **{r}** `{info['header']}` ({info['key']}, sha256 `{info['sha256'][:12]}`). {chains}.")
    w(f"- Missing pilot pages: " + ", ".join(f"{r}: {', '.join(p) or 'none'}" for r, p in meta["missing_pages"].items()))
    w("")
    w("## Checks")
    w("")
    w("| reader | step | from > to | bitrans claims reversible | file lines differing after round trip | pilot loci differing |")
    w("|---|---|---|---|---|---|")
    for rt in meta["round_trips"]:
        claim = "yes" if rt["claimed"] else f"no ({rt['reverse_error'] or 'uni-directional header'})"
        w(f"| {rt['reader']} | {rt['rules']} -{rt['direction']} | {rt['from']} > {rt['to']} | {claim} | "
          f"{rt.get('differing_lines_file', '-')} | {len(rt.get('differing_loci_pilot', [])) if 'differing_loci_pilot' in rt else '-'} |")
    w("")
    for cc in meta["cross_checks"]:
        w(f"- Cross-check: {cc['reader']} converted to {cc['target']} vs `{cc['key']}`: "
          f"{'identical' if cc['identical'] else str(cc['differing_lines']) + ' lines differ'}.")
    w(f"- Word-by-word conversion vs whole-file conversion, loci disagreeing: {meta['word_line_mismatches']}.")
    w("")
    w("## Per page")
    w("")
    w("| folio | " + " | ".join(f"{r} loci / words" for r in readers) + " | word counts equal (all readers, shared loci) |")
    w("|---|" + "---|" * (len(readers) + 1))
    by = collections.defaultdict(lambda: collections.defaultdict(dict))
    for row in lines:
        by[row["folio"]][row["reader"]][row["locus_num"]] = row["n_words"]
    for folio in pilot:
        cells = []
        for r in readers:
            d = by[folio].get(r, {})
            cells.append(f"{len(d)} / {sum(d.values())}")
        shared = set.intersection(*(set(by[folio].get(r, {})) for r in readers)) if all(by[folio].get(r) for r in readers) else set()
        eq = sum(1 for n in shared if len({by[folio][r][n] for r in readers}) == 1)
        w(f"| {folio} | " + " | ".join(cells) + f" | {eq} of {len(shared)} ({_pct(eq, len(shared))}) |")
    w("")
    w("## Reader agreement on Eva text (first readings, ligature brackets removed)")
    w("")
    eva = collections.defaultdict(dict)
    for row in words:
        eva[(row["folio"], row["locus_num"])].setdefault(row["reader"], []).append(row["eva_first"])
    w("| pair | shared loci | identical word sequence | same word count |")
    w("|---|---|---|---|")
    for a, b in itertools.combinations(readers, 2):
        keys = [k for k, v in eva.items() if a in v and b in v]
        same = sum(1 for k in keys if eva[k][a] == eva[k][b])
        cnt = sum(1 for k in keys if len(eva[k][a]) == len(eva[k][b]))
        w(f"| {a}-{b} | {len(keys)} | {same} ({_pct(same, len(keys))}) | {cnt} ({_pct(cnt, len(keys))}) |")
    w("")
    w("## Word flags and conversion residue")
    w("")
    flags = ["has_alt", "has_unreadable", "has_ligature", "has_high_ascii"]
    w("| reader | words | " + " | ".join(flags) + " | Eva residue | STA residue |")
    w("|---|---|" + "---|" * (len(flags) + 2))
    for r in readers:
        ws = [x for x in words if x["reader"] == r]
        w(f"| {r} | {len(ws)} | " + " | ".join(str(sum(x[f] for x in ws)) for f in flags)
          + f" | {sum(1 for x in ws if x['eva_residue'])} | {sum(1 for x in ws if x['sta_residue'])} |")
    res = collections.Counter(c for x in words for c in x["eva_residue"])
    if res:
        w("")
        w("Eva residue characters (count): " + ", ".join(f"`{c}` {n}" for c, n in res.most_common()))
    sep = collections.Counter((x["reader"], x["sep_after"]) for x in words)
    w("")
    w("## Separators after words")
    w("")
    kinds = sorted({k for _, k in sep})
    w("| reader | " + " | ".join(kinds) + " |")
    w("|---|" + "---|" * len(kinds))
    for r in readers:
        w(f"| {r} | " + " | ".join(str(sep[(r, k)]) for k in kinds) + " |")
    path = cfg.path_of("qa") / "transcriptions" / "report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path
