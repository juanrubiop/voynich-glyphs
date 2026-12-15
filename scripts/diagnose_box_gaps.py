"""Trace the saved comparison's missing reader identities through the L1 bridge and XML box readings."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import cache
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageOps

from voynich_glyphs.config import Config, hash_config
from voynich_glyphs.images import load_s1
from voynich_glyphs.registration.boxes import load_boxes, normalise
from voynich_glyphs.sources.http import sha256_file
from voynich_glyphs.textalign import AlignCosts
from voynich_glyphs.words.build import align_locus


BOX_GAPS = {
    "aligned source word has no linked box",
    "no registered box linked to locus",
    "no registered boxes on page",
    "excluded fit",
}
READER_GAP = "reader word unmatched in locus alignment"


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def identity(b):
    if b.get("source_reader"):
        return b["source_reader"], b["line_id"], b["source_word_index"]
    if b["it_locus_id"] is not None and b["it_word_index"] is not None:
        return "IT", b["it_locus_id"], b["it_word_index"]
    return None


def reverse_alignment(source, reader, costs, **options):
    """Preserve every source ID in a merge; a split gives each reader token the same source ID."""
    result = defaultdict(list)
    for i, (indices, _, _) in align_locus(source, reader, costs, **options).items():
        for j in indices:
            result[j].append(i)
    return result


def candidate_frames(pages, boxes):
    """Return all candidate S1 frames. Cross-scan token identity cannot itself resolve a damaged fold."""
    frames = defaultdict(list)
    for p in pages:
        frames[p.get("transcription_folio", p["folio"])].append(p["folio"])
    for b in boxes:
        if b["folio"] not in frames[b["transcription_folio"]]:
            raise ValueError(f"{b['folio']}: box points to a different transcription folio")
    return frames


def position_hints(source_words, other_words):
    """Ordinal clues only. Unequal-length loci need equal-width, unshifted runs between matching words."""
    source = [w["eva_first"] for w in source_words]
    other = [w["eva_first"] for w in other_words]
    if len(source) == len(other):
        return {s["word_index"]: o for s, o in zip(source_words, other)}
    hints = {}
    chunks = SequenceMatcher(None, source, other, autojunk=False).get_opcodes()
    for pos, (op, i, stop, j, end) in enumerate(chunks):
        if (op == "replace" and i == j and stop == end and 0 < pos < len(chunks) - 1
                and chunks[pos - 1][0] == chunks[pos + 1][0] == "equal"):
            hints.update((source_words[k]["word_index"], other[k]) for k in range(i, stop))
    return hints


def baseline_overlays(base, dest, folios, boxes, words):
    """Show disagreement between the box reading and the linked source on the original S1 scan."""
    dest.mkdir(parents=True, exist_ok=True)
    by_frame = defaultdict(list)
    for b in boxes:
        by_frame[b["folio"]].append(b)
    text = {(rd, lid, w["word_index"]): w["eva_first"] for (rd, lid), rows in words.items() for w in rows}
    drop = base["registration"]["boxes"]["link"]["drop_chars"]
    for folio in folios:
        im = Image.fromarray(load_s1(base, folio))
        draw = ImageDraw.Draw(im)
        matched = 0
        for b in by_frame[folio]:
            tid = identity(b)
            same = tid is not None and normalise(text[tid], drop) == normalise(b["box_text"], drop)
            matched += same
            x, y = b["x"], b["y"]
            draw.rectangle((x, y, x + b["w"], y + b["h"]), outline="#19a9d0" if same else "#e54138", width=4)
        im.thumbnail((1300, 1300))
        im = ImageOps.expand(im, border=(0, 30, 0, 0), fill="white")
        count = len(by_frame[folio])
        label = (f"{folio}   {matched}/{count} box readings match linked source after dropping unreadable marks.  "
                 "Blue = match, red = unequal or unlinked")
        ImageDraw.Draw(im).text((7, 8), label, fill="black")
        im.save(dest / f"{folio}.jpg")


def diagnose(base, cfg, missing_path, variant, dest, relinked_boxes, alignment, overlays=()):
    dest.mkdir(parents=True, exist_ok=True)
    words = defaultdict(list)
    trans_dir = base.path_of("transcriptions")
    columns = ["reader", "folio", "locus_id", "word_index", "eva_first", "native_first"]
    for row in pq.read_table(trans_dir / "words.parquet", columns=columns).to_pylist():
        words[row["reader"], row["locus_id"]].append(row)
    for rows in words.values():
        rows.sort(key=lambda r: r["word_index"])
    types = {(l["reader"], l["locus_id"]): l["locus_type"]
             for l in pq.read_table(trans_dir / "lines.parquet", columns=["reader", "locus_id", "locus_type"])
             .to_pylist()}
    box_path = base.path_of("registration") / "boxes.parquet"
    boxes = pq.read_table(box_path).to_pylist()
    if overlays:
        baseline_overlays(base, dest / "overlays", overlays, boxes, words)
    source_hashes = {b["config_hash"] for b in boxes}
    before = {tid for b in boxes if (tid := identity(b))}
    with missing_path.open(newline="") as fh:
        gaps = [r for r in csv.DictReader(fh) if r["build"] == variant and r["reason"] in BOX_GAPS | {READER_GAP}]
    if not gaps or {r["config_hash"] for r in gaps} != source_hashes:
        raise ValueError("Missing-word inventory and baseline L1 snapshot are empty or their hashes differ")
    baseline_hash, = source_hashes
    frames = candidate_frames(base["pilot"], boxes)
    if relinked_boxes:
        revised = pq.read_table(relinked_boxes).to_pylist()
        fields = ("folio", "box_index", "x", "y", "w", "h", "box_text", "s1_image_id")
        def geometry(rows):
            return sorted(tuple(b[k] for k in fields) for b in rows)

        if geometry(boxes) != geometry(revised):
            raise ValueError("Relinked snapshot changed baseline geometry or omitted existing boxes")
        boxes = revised
    after = {tid for b in boxes if (tid := identity(b))}
    by_page = defaultdict(list)
    for b in boxes:
        by_page[b["transcription_folio"]].append(b)
    priority = cfg["model_boxes"]["reader_priority"]
    costs = AlignCosts.from_cfg(alignment["words"]["align"])

    reviewed = alignment["words"].get("reviewed_links", [])
    groups = alignment["words"].get("reviewed_groups", [])
    extras = {(e["reader"], e["locus_id"], e["word_index"]): e for e in cfg.data.get("model_fill", {}).get("extra_targets", [])}
    if any(not any(w["word_index"] == i and w["folio"] == e["folio"] for w in words.get((rd, lid), []))
           for (rd, lid, i), e in extras.items()):
        raise ValueError("Reviewed target absent from the source transcription")

    @cache
    def reverse(src, rd, lid):
        options = dict(reviewed_links=reviewed, reviewed_groups=groups) if reviewed or groups else {}
        return reverse_alignment(words[src, lid], words[rd, lid], costs, **options)

    @cache
    def xml(f):
        bf = load_boxes(base, f)
        return bf.boxes if bf is not None else []

    drop = cfg["registration"]["boxes"]["link"]["drop_chars"]
    # Downstream source/config pins must not change the inventory they pin. Fingerprint just the
    # effective policies and the files read (the L0 manifest pins the XML member checksums).
    input_files = {"transcriptions": trans_dir / "words.parquet", "lines": trans_dir / "lines.parquet",
                   "baseline_boxes": box_path, "relinked_boxes": relinked_boxes or box_path,
                   "inventory": missing_path, "manifest": base.path_of("l0_manifest")}
    alignment_hash = hash_config(dict(alignment["words"]["align"], reviewed_links=reviewed, reviewed_groups=groups))
    diagnostic_hash = hash_config({"inputs": {k: sha256_file(p) for k, p in input_files.items()},
                                  "priority": priority, "drop_chars": drop,
                                  "alignment_hash": alignment_hash, "variant": variant, "extra_targets": list(extras.values())})

    provenance = dict(config_hash=diagnostic_hash, alignment_hash=alignment_hash, baseline_hash=baseline_hash)

    @cache
    def parallel(src, rd, lid):
        return position_hints(words[src, lid], words.get((rd, lid), []))

    source_rows = {}
    reader_rows = []
    summary = defaultdict(Counter)

    def source_row(f, tid):
        src, lid, i = tid
        token = next(w for w in words[src, lid] if w["word_index"] == i)
        old_boxes = by_page[f]
        normalized = normalise(token["eva_first"], drop)
        present_text = [b for b in xml(f) if normalized and normalise(b.text, drop) == normalized]
        model_page = any(b["box_source"].startswith("vision_model") for b in old_boxes)
        spare_xml = [b["box_index"] for b in old_boxes if normalise(b["box_text"], drop) == normalized
                     and identity(b) is None]
        if tid in after:
            cause = "existing box linked"
        elif tid in extras:
            cause = "additional word in another reading"
        elif not old_boxes:
            cause = "no registered boxes on page"
        elif model_page:
            cause = "model source omitted token"
        elif not normalized:
            cause = "unreadable transcription"
        elif src != "IT":
            cause = "no IT transcription at locus"
        elif present_text:
            cause = ("matching XML spelling needs disambiguation" if spare_xml or not relinked_boxes
                     else "matching XML boxes linked elsewhere")
        else:
            cause = "no matching XML spelling"
        hint = extras.get(tid, {}).get("hint", "")
        if src == "IT" and not normalized:
            # Textual clues in the prompt do not replace the identity or link another reading.
            alternatives = []
            for rd in priority:
                if rd != src:
                    other = parallel(src, rd, lid).get(i, "")
                    if other and normalise(other, drop):
                        alternatives.append(f"{rd} {other}")
            if alternatives:
                hint = "Possible parallel readings at this position: " + ", ".join(alternatives)
        return dict(folio=f, reader=src, locus_id=lid, word_index=i, eva_first=token["eva_first"],
                    locus_type=types[src, lid], cause=cause,
                    xml_exact_count=len(present_text), unlinked_xml_indices=" ".join(map(str, spare_xml)),
                    hint=hint, had_baseline_box=int(tid in before),
                    has_corrected_box=int(tid in after), reader_gaps=0,
                    **provenance)

    for gap in gaps:
        f, rd, lid = gap["folio"], gap["reader"], gap["locus_id"]
        i = int(gap["word_index"])
        src = next(r for r in priority if words.get((r, lid)))
        ids = [(src, lid, j) for j in reverse(src, rd, lid).get(i, [])]
        # Reviewed extra readings can introduce one physical token on a locus that has IT.
        for tid in extras:
            extra_src, extra_lid, extra_i = tid
            if (extra_lid == lid and tid not in ids
                    and extra_i in reverse(extra_src, rd, lid).get(i, [])):
                ids.append(tid)
        for tid in ids:
            if tid not in source_rows:
                source_rows[tid] = source_row(f, tid)
            source_rows[tid]["reader_gaps"] += 1
        if not ids:
            cause = "reader alignment gap"
        elif gap["reason"] == READER_GAP and any(t in after for t in ids):
            cause = "reader link repaired"
        elif any(t in after for t in ids):
            cause = "existing box linked"
        else:
            causes = sorted({source_rows[t]["cause"] for t in ids})
            cause = " + ".join(causes)
        reader_rows.append(dict(folio=f, reader=rd, locus_id=lid, word_index=i,
                                eva_first=next(w["eva_first"] for w in words[rd, lid] if w["word_index"] == i),
                                source_reader=" ".join(dict.fromkeys(t[0] for t in ids)) or src,
                                source_word_indices=" ".join(str(t[2]) for t in ids),
                                original_reason=gap["reason"], cause=cause,
                                **provenance))
        summary[f][cause] += 1

    # Identity repairs can expose omissions previously hidden behind an incorrect box. Include IT
    # targets with no surviving reader mapping as well as loci represented only by another reader.
    for lid in {lid for _, lid in words}:
        src = next((r for r in priority if words.get((r, lid))), None)
        if src is None:
            continue
        for w in words[src, lid]:
            tid = (src, lid, w["word_index"])
            if tid not in after and tid not in source_rows:
                source_rows[tid] = source_row(w["folio"], tid)

    for tid, extra in extras.items():
        if tid not in source_rows:
            source_rows[tid] = source_row(extra["folio"], tid)
    source_fields = ["folio", "reader", "locus_id", "word_index", "eva_first", "locus_type", "cause",
                     "xml_exact_count", "unlinked_xml_indices", "hint", "had_baseline_box", "has_corrected_box", "reader_gaps",
                     "config_hash", "alignment_hash", "baseline_hash"]
    sources = sorted(source_rows.values(), key=lambda r: (r["folio"], r["locus_id"], r["word_index"]))
    write_csv(dest / "source_identities.csv", sources, source_fields)
    targets = [dict(frame=frame, **s) for s in sources if s["cause"] in {
        "no registered boxes on page", "no IT transcription at locus", "no matching XML spelling",
        "model source omitted token", "unreadable transcription", "matching XML boxes linked elsewhere",
        "additional word in another reading",
    } for frame in frames[s["folio"]]]
    write_csv(dest / "source_targets.csv", targets, ["frame", *source_fields])
    write_csv(dest / "reader_gaps.csv", reader_rows, list(reader_rows[0]))
    causes = sorted({r["cause"] for r in reader_rows})
    page_rows = [dict(folio=f, reader_gaps=sum(v.values()), **{c: v[c] for c in causes},
                      **provenance) for f, v in summary.items()]
    page_rows.sort(key=lambda r: -r["reader_gaps"])
    write_csv(dest / "pages.csv", page_rows, list(page_rows[0]))
    return sources, targets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-config", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--alignment-config", required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--overlays", nargs="*", default=[], metavar="FRAME")
    parser.add_argument("--variant", default="v2")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--relinked-boxes", type=Path, help="Full baseline L1 box rows with corrected links")
    args = parser.parse_args()
    sources, targets = diagnose(Config.load(args.baseline_config), Config.load(args.config),
                                args.inventory, args.variant, args.out, args.relinked_boxes,
                                Config.load(args.alignment_config), args.overlays)
    print(f"{len(sources)} source identities, {len(targets)} target/frame rows")
