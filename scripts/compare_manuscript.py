"""Measure manuscript coverage against transcription identities and compare L2/L5/L6 per page.

Use --before and --after with build configs sharing the transcription tables. CSV reports go to
the after build's QA comparison directory. Missing-word rows give zero-based IVTFF word indices.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from functools import cache

import pyarrow.parquet as pq

from voynich_glyphs.config import Config
from voynich_glyphs.textalign import AlignCosts
from voynich_glyphs.words.build import align_locus


def table_rows(path, columns, expected_hash=None, **side_hashes):
    """Stream selected columns. Shared transcription tables retain their original config hash."""
    hashes = {"config_hash": expected_hash, **side_hashes} if expected_hash else side_hashes
    for batch in pq.ParquetFile(path).iter_batches(columns=[*columns, *hashes]):
        for field, expected in hashes.items():
            if batch.column(field).unique().to_pylist() != [expected]:
                raise ValueError(f"{path} contains rows from a different config ({field})")
        yield from batch.select(columns).to_pylist()


def share(n, d):
    return n / d if d else None


def page_rates(counts, readers):
    """Expose integer counts even for empty pages and leave undefined fractions blank."""
    row = {k: counts[k] for k in ("boxes", "agree", "positions", "units")}
    row["agreement"] = share(counts["agree"], counts["positions"])
    for rd in readers:
        for field in ("one", "units", "transcribed", "covered"):
            key = f"{rd}_{field}"
            row[key] = counts[key]
        row[f"{rd}_one_to_one"] = share(counts[f"{rd}_one"], counts["boxes"])
    return row


def summarize(cfg, aliases=None, *, input_hash=None, result_hash=None, recover_dir=None, recover_hash=None):
    """Count unique reader tokens linked to L5 units or units in an L10 recovery directory.

    input_hash identifies the saved registration and L2 tables. result_hash identifies the
    glyph and agreement tables. Both default to the pipeline config hash. For L10, a supplied
    recover_hash also verifies the recovery policy on every word, unit and agreement row.
    """
    if recover_hash is not None and recover_dir is None:
        raise ValueError("recover_hash requires a recovery directory")
    readers = cfg["glyphs"]["readers"]
    meta = cfg["words"]["metadata_reader"]
    bridge = cfg["registration"]["boxes"]["bridge_reader"]
    trans_dir = cfg.path_of("transcriptions")
    input_hash = input_hash or cfg.hash
    result_hash = result_hash or cfg.hash
    layer = "L10" if recover_dir is not None else "L5"
    glyph_dir = recover_dir if recover_dir is not None else cfg.path_of("glyphs")
    agreement = (recover_dir / "agreement.parquet" if recover_dir is not None
                 else cfg.path_of("agreement") / "words.parquet")
    side_hashes = {"recover_config_hash": recover_hash} if recover_hash is not None else {}
    physical = {p["folio"]: p.get("transcription_folio", p["folio"]) for p in cfg["pilot"]}
    physical.update(aliases or {})
    pages = {f: Counter() for f in physical.values()}
    section = {r["folio"]: r["illustration"]
               for r in table_rows(trans_dir / "lines.parquet", ["reader", "folio", "illustration"])
               if r["reader"] == meta}
    by_locus = defaultdict(list)
    targets = {}
    bridge_words = {}
    for w in table_rows(trans_dir / "words.parquet", ["reader", "folio", "locus_id", "word_index", "eva_first"]):
        if w["folio"] not in pages:
            continue
        rd, lid, i = w["reader"], w["locus_id"], w["word_index"]
        by_locus[rd, lid].append(w)
        if rd == bridge:
            bridge_words[lid, i] = w["folio"]
        if rd in readers:
            key = (rd, lid, i)
            if key in targets:
                raise ValueError(f"duplicate transcription identity {key}")
            targets[key] = w["folio"]
            pages[w["folio"]][f"{rd}_transcribed"] += 1
    for words in by_locus.values():
        words.sort(key=lambda w: w["word_index"])

    # Determine the actual bridge reader independently for each placed locus (model boxes can use ZL).
    l1 = cfg.path_of("registration") / "boxes.parquet"
    cols = ["folio", "box_index", "line_id", "it_locus_id"]
    if "source_reader" in pq.read_schema(l1).names:
        cols.append("source_reader")
    source = defaultdict(set)
    registered = set()
    for box in table_rows(l1, cols, input_hash):
        key = (box["folio"], box["box_index"])
        if key in registered:
            raise ValueError(f"{key}: duplicate registered box")
        registered.add(key)
        if box.get("source_reader"):
            source[box["line_id"]].add(box["source_reader"])
        elif box["it_locus_id"]:
            source[box["it_locus_id"]].add(bridge)

    links = defaultdict(list)
    box_loci = {}
    bridge_for_box = {}
    cols = ["word_id", "folio", "box_index", "it_locus_id", "it_word_index"]
    for rd in readers:
        cols.extend(f"{rd.lower()}_{c}" for c in ["locus_id", "word_indices", "alignment"])
    for box in table_rows(cfg.path_of("words") / "words.parquet", cols, input_hash):
        page = pages[physical[box["folio"]]]
        page["boxes"] += 1
        wid = box["word_id"]
        key = (box["folio"], box["box_index"])
        if key not in registered or (wid, readers[0]) in box_loci:
            raise ValueError(f"{key}: unregistered or duplicate L2 word {wid}")
        registered.remove(key)
        it_key = (box["it_locus_id"], box["it_word_index"])
        if it_key[0] is not None and it_key[1] is not None:
            if bridge_words.get(it_key) != physical[box["folio"]]:
                raise ValueError(f"{wid}: box has unknown {bridge} link {it_key}")
            bridge_for_box[wid] = it_key
        for rd in readers:
            k = rd.lower()
            lid = box[f"{k}_locus_id"]
            box_loci[wid, rd] = lid
            page[f"{rd}_one"] += box[f"{k}_alignment"] == "1:1"
            for i in box[f"{k}_word_indices"]:
                links[rd, lid, i].append(wid)

    if registered:
        raise ValueError(f"{len(registered)} registered boxes have no L2 row")
    placed_bridge = set(bridge_for_box.values())

    statuses = {}
    reported_units = Counter()
    for w in table_rows(glyph_dir / "words.parquet", ["word_id", "method", "status", "n_units"],
                        result_hash, **side_hashes):
        key = w["word_id"], w["method"]
        if (key[0], readers[0]) not in box_loci or key in statuses:
            raise ValueError(f"{key}: orphan or duplicate {layer} word")
        statuses[key] = w["status"]
        reported_units[key] = w["n_units"]
    observed_units = Counter()
    covered = set()
    covered_bridge = set()
    for u in table_rows(glyph_dir / "units.parquet",
                        ["word_id", "folio", "method", "reader_word_index"], result_hash, **side_hashes):
        rd = u["method"]
        observed_units[u["word_id"], rd] += 1
        page = pages[physical[u["folio"]]]
        page["units"] += 1
        if rd in readers:
            page[f"{rd}_units"] += 1
            key = (rd, box_loci[u["word_id"], rd], u["reader_word_index"])
            if targets.get(key) != physical[u["folio"]] or u["word_id"] not in links[key]:
                raise ValueError(f"{u['word_id']}: glyph has no matching transcription link {key}")
            covered.add(key)
            if u["word_id"] in bridge_for_box:
                covered_bridge.add(bridge_for_box[u["word_id"]])

    if observed_units != reported_units:
        raise ValueError(f"{layer} word counts differ from the unit table")
    expected_all = {wid: n for (wid, rd), n in observed_units.items()
                    if rd == readers[0] and all(observed_units[wid, r] for r in readers)}
    agreement_layer = "L10" if recover_dir is not None else "L6"
    for w in table_rows(agreement,
                        ["word_id", "folio", "method_b", "n_same_family", "n_a"], result_hash, **side_hashes):
        if w["method_b"] == "all":
            if expected_all.pop(w["word_id"], None) != w["n_a"] or not 0 <= w["n_same_family"] <= w["n_a"]:
                raise ValueError(f"{w['word_id']}: inconsistent {agreement_layer} agreement counts")
            page = pages[physical[w["folio"]]]
            page["agree"] += w["n_same_family"]
            page["positions"] += w["n_a"]

    if expected_all:
        raise ValueError(f"{len(expected_all)} comparable words have no all-reader {agreement_layer} row")

    @cache
    def aligned_indices(rd, lid):
        # Reproduce the full-locus L2 alignment only for missing words. An aligned index absent
        # from L2 means its source token had no linked box. A gap in the DP has a different cause.
        indices = set()
        for src in source[lid]:
            result = align_locus(by_locus[src, lid], by_locus[rd, lid], AlignCosts.from_cfg(cfg["words"]["align"]),
                                 reviewed_links=cfg["words"].get("reviewed_links", ()),
                                 reviewed_groups=cfg["words"].get("reviewed_groups", ()))
            indices.update(i for aligned, _, _ in result.values() for i in aligned)
        return indices

    excluded = cfg["registration"]["boxes"].get("exclude_pages") or {}
    missing = []
    for key, folio in sorted(targets.items()):
        rd, lid, i = key
        if key in covered:
            pages[folio][f"{rd}_covered"] += 1
            continue
        if not pages[folio]["boxes"]:
            reason = "excluded fit" if folio in excluded else "no registered boxes on page"
        elif not source[lid]:
            reason = "no registered box linked to locus"
        elif not links[key]:
            reason = ("aligned source word has no linked box" if i in aligned_indices(rd, lid)
                      else "reader word unmatched in locus alignment")
        else:
            outcomes = {"linked reader units cover other tokens" if observed_units[wid, rd]
                        else statuses.get((wid, rd), f"no usable {layer} graph") for wid in links[key]}
            reason = " / ".join(sorted(outcomes))
        missing.append(dict(reader=rd, folio=folio, locus_id=lid, word_index=i, reason=reason))

    sections = defaultdict(Counter)
    all_pages = Counter()
    for folio, counts in pages.items():
        sections[section.get(folio) or "unclassified"].update(counts)
        all_pages.update(counts)
    locus_missing = Counter((r["reader"], r["folio"], r["locus_id"], r["reason"]) for r in missing)
    locus_total_missing = Counter((r["reader"], r["locus_id"]) for r in missing)
    tables = {
        "pages": [dict(folio=f, section=section.get(f) or "unclassified", **page_rates(c, readers))
                  for f, c in pages.items()],
        "sections": [dict(section=s, **page_rates(c, readers)) for s, c in sorted(sections.items())],
        "coverage": [dict(reader=rd, transcribed=all_pages[f"{rd}_transcribed"], covered=all_pages[f"{rd}_covered"],
                          coverage=share(all_pages[f"{rd}_covered"], all_pages[f"{rd}_transcribed"]))
                     for rd in readers],
        "missing_words": missing,
        "missing_loci": [
            dict(reader=rd, folio=f, locus_id=lid, transcribed=len(by_locus[rd, lid]),
                 covered=len(by_locus[rd, lid]) - locus_total_missing[rd, lid], reason=reason, missing=n)
            for (rd, f, lid, reason), n in sorted(locus_missing.items())
        ],
        "bridge_coverage": [dict(bridge=bridge, transcribed=len(bridge_words), with_box=len(placed_bridge),
                                 with_any_reader_units=len(covered_bridge),
                                 coverage=share(len(covered_bridge), len(bridge_words)))],
        "missing_bridge_words": [
            dict(reader=bridge, folio=bridge_words[key], locus_id=key[0], word_index=key[1],
                 reason="linked box has no reader units" if key in placed_bridge else "no linked box")
            for key in sorted(bridge_words.keys() - covered_bridge)
        ],
        "totals": [page_rates(all_pages, readers)],
    }
    return tables


def compare(before, after):
    if (before.path_of("transcriptions").resolve() != after.path_of("transcriptions").resolve()
            or before["glyphs"]["readers"] != after["glyphs"]["readers"]):
        raise ValueError("Both builds must use the same transcriptions and readers")
    # Report the same logical folios in both runs. A newly identified second scan counted as a
    # coverage-only canvas in the older build, so it must not also appear as a separate folio.
    aliases = {}
    for cfg in [before, after]:
        for p in cfg["pilot"]:
            if "transcription_folio" in p:
                old = aliases.setdefault(p["folio"], p["transcription_folio"])
                if old != p["transcription_folio"]:
                    raise ValueError(f"{p['folio']}: inconsistent logical folio across builds")
    reports = defaultdict(list)
    for tag, cfg in [("v1", before), ("v2", after)]:
        chash = cfg.hash
        for name, rows in summarize(cfg, aliases).items():
            reports[name].extend(dict(build=tag, config_hash=chash, **r) for r in rows)

    dest = after.path_of("qa") / "comparison"
    dest.mkdir(parents=True, exist_ok=True)
    empty_fields = {
        "missing_words": ["reader", "folio", "locus_id", "word_index", "reason"],
        "missing_bridge_words": ["reader", "folio", "locus_id", "word_index", "reason"],
        "missing_loci": ["reader", "folio", "locus_id", "transcribed", "covered", "reason", "missing"],
    }
    for name, rows in reports.items():
        with (dest / f"{name}.csv").open("w", newline="", encoding="utf-8") as fh:
            fields = list(rows[0]) if rows else ["build", "config_hash", *empty_fields[name]]
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    args = parser.parse_args()
    reports = compare(Config.load(args.before), Config.load(args.after))
    for row in reports["coverage"]:
        print(f"{row['build']} {row['reader']} {row['covered']:,}/{row['transcribed']:,} ({row['coverage']:.2%})")
