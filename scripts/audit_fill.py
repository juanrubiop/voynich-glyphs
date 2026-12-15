"""Verify retained S1 geometry, supplemental placements and the reader-word coverage comparison."""

from __future__ import annotations

import argparse
import ast
import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import pyarrow.parquet as pq

from voynich_glyphs.config import Config
from voynich_glyphs.registration.model_fill import _overlap
from voynich_glyphs.registration.model_fill_overlap import reviewed_ring_boxes
from voynich_glyphs.registration.model_fill_retry import _line_check, reviewed_anchors
from voynich_glyphs.registration.model_geometry import iou
from voynich_glyphs.sources.http import sha256_file

RECT = ("x", "y", "w", "h")
BOX_GAPS = {"aligned source word has no linked box", "no registered box linked to locus",
            "reader word unmatched in locus alignment", "no registered boxes on page", "excluded fit"}


def indexed(rows, fields):
    result = {}
    for row in rows:
        key = tuple(row[c] for c in fields)
        if key in result:
            raise ValueError(f"duplicate {fields}: {key}")
        result[key] = row
    return result


def same_fields(before, after, fields):
    for key, old in before.items():
        if key not in after or any(old[c] != after[key][c] for c in fields):
            raise ValueError(f"baseline geometry or identity changed at {key} ({fields})")


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as fh:
        yield from csv.DictReader(fh)


def corners(row, prefix=""):
    x, y, w, h = (row[prefix + c] for c in RECT)
    return x, y, x + w, y + h


def audit_registrations(before, after):
    key = ["folio", "box_index"]

    def read(cfg, layer, file, cols):
        return indexed(pq.read_table(cfg.path_of(layer) / file, columns=cols).to_pylist(), key)

    base_cols = ["s1_image_id", "transcription_folio", "source_config_hash", "box_source", "box_text",
                 *RECT, *("frame_" + c for c in RECT)]
    base = read(before, "registration", "boxes.parquet", [*key, *base_cols, "config_hash"])
    current = read(after, "registration", "boxes.parquet", [
        *key, *base_cols, "config_hash", "source_reader", "line_id", "source_word_index", "coverage_word"])
    hashes = {b["config_hash"] for b in base.values()}
    if len(hashes) != 1 or {b["config_hash"] for b in current.values()} != {after.hash}:
        raise ValueError("unexpected registration config hashes")
    same_fields(base, current, base_cols)
    word_cols = ["word_id", *("box_" + c for c in RECT)]
    old_words = read(before, "words", "words.parquet", [*key, *word_cols])
    new_words = read(after, "words", "words.parquet", [*key, *word_cols, "box_source"])
    if old_words.keys() != base.keys() or new_words.keys() != current.keys():
        raise ValueError("L1/L2 frame-local indices differ")
    same_fields(old_words, new_words, word_cols)
    for k, row in new_words.items():
        if row["box_source"] != current[k]["box_source"] or corners(row, "box_") != corners(current[k]):
            raise ValueError(f"L1/L2 geometry or source differs on {k}")
    new = [current[k] for k in current.keys() - base.keys()]
    return len(base), new, hashes.pop()


def check_reviewed_conflict(after, src, row, audit, new):
    """Recheck a specifically identified conflicting word against final S1 frame geometry."""
    frame = row["folio"]
    spec = src["model_fill"].get("reviewed_conflicts", {}).get(frame)
    if (not spec or row["s1_image_id"] != spec["s1_image_id"] or row["source_reader"] != spec["reader"]
            or row["line_id"] != spec["locus"] or row["source_word_index"] not in spec["word_indices"]
            or str(spec["conflict_box"]["box_index"]) != audit.get("reviewed_conflict_box")
            or not audit.get("exclusive_resnap")):
        raise ValueError(f"{frame}: placement lacks a matching reviewed conflict")
    registered = pq.read_table(after.path_of("registration") / "boxes.parquet", filters=[("folio", "=", frame)],
                               columns=["box_index", "box_text", "it_locus_id", "it_word_index", *RECT]).to_pylist()
    conflict = spec["conflict_box"]
    neighbor, = [b for b in registered if b["box_index"] == conflict["box_index"]]
    if (neighbor["box_text"] != conflict["text"] or neighbor["it_locus_id"] != conflict["it_locus_id"]
            or neighbor["it_word_index"] != conflict["it_word_index"]):
        raise ValueError(f"{frame}: neighboring word differs from reviewed identity")
    same_line = {b["source_word_index"]: b for b in new if (b["folio"], b["source_reader"], b["line_id"])
                 == (frame, spec["reader"], spec["locus"])}
    occupied = {b["box_index"]: corners(b) for b in registered}
    anchors = reviewed_anchors(spec, registered, occupied, {i: (None, corners(b)) for i, b in same_line.items()})
    if len(anchors) != 2:
        raise ValueError(f"{frame}: both reviewed writing-line anchors are required")
    left, right = [rect for _, rect in anchors]
    boxes = [corners(b) for b in registered if b["box_index"] not in (conflict["box_index"], row["box_index"])
             and b["w"] > 0 and b["h"] > 0]
    raw, refined, resnap = [ast.literal_eval(audit[k]) for k in ("raw", "refined", "exclusive_resnap")]
    for r in (raw, refined, resnap):
        if (not _line_check(r, left, right, spec["max_center_offset_heights"])
                or any(_overlap(r, b) >= src["model_fill"]["max_existing_overlap"] for b in boxes)):
            raise ValueError(f"{frame}: reviewed placement overlaps another word or leaves its line")
    replay, = pq.read_table(after.path_of("words") / "words.parquet",
                            filters=[("folio", "=", frame), ("box_index", "=", row["box_index"])],
                            columns=["snapped", *RECT]).to_pylist()
    if (not replay["snapped"] or not _line_check(corners(replay), left, right, spec["max_center_offset_heights"])
            or min(iou(raw, refined), iou(refined, resnap), iou(refined, corners(replay))) < spec["min_snap_iou"]):
        raise ValueError(f"{frame}: unstable reviewed placement")


def check_reviewed_ring(after, src, row, audit):
    rules = [r for r in src["model_fill"].get("reviewed_ring_overlap", [])
             if (r["frame"], r["reader"], r["locus_id"], r["word_index"]) ==
             (row["folio"], row["source_reader"], row["line_id"], row["source_word_index"])]
    if len(rules) != 1:
        raise ValueError(f"{row['folio']}: no unique reviewed ring target matches the placement")
    registered = pq.read_table(after.path_of("registration") / "boxes.parquet", filters=[("folio", "=", row["folio"])],
                               columns=["box_index", "s1_image_id", "it_locus_id", "it_word_index", *RECT]).to_pylist()
    declared = set(ast.literal_eval(audit["reviewed_ring_boxes"]))
    raw, refined = [ast.literal_eval(audit[k]) for k in ("raw", "refined")]
    replay, = pq.read_table(after.path_of("words") / "words.parquet",
                            filters=[("folio", "=", row["folio"]), ("box_index", "=", row["box_index"])],
                            columns=["snapped", *RECT]).to_pylist()
    final = corners(replay)
    if not replay["snapped"] or iou(final, refined) < rules[0]["min_snap_iou"]:
        raise ValueError(f"{row['folio']}: reviewed ring placement changed in L2")
    for r in (raw, refined, final):
        permitted = reviewed_ring_boxes(rules[0], registered, r)
        if not permitted or declared != permitted:
            raise ValueError(f"{row['folio']}: target outside reviewed ring interval")
        for b in registered:
            if b["box_index"] not in permitted | {row["box_index"]} and b["w"] > 0 and b["h"] > 0:
                if _overlap(r, corners(b)) >= src["model_fill"]["max_existing_overlap"]:
                    raise ValueError(f"{row['folio']}: ring target overlaps another word")
    if iou(raw, refined) < rules[0]["min_snap_iou"]:
        raise ValueError(f"{row['folio']}: unstable ring placement")


def audit_model(after, new):
    spec = after["registration"]["assembly"]
    name, = spec["additional_box_sources"]
    src = Config.load(after.root / spec["sources"][name]["config"], root=after.root)
    pin = src["model_fill"]
    targets_file = src.root / pin["targets"]
    if sha256_file(targets_file) != pin["sha256"]["targets"]:
        raise ValueError("model target inventory differs from the pinned input")
    identity = ["frame", "reader", "locus_id", "word_index"]
    targets = indexed(csv_rows(targets_file), identity)
    audit_dir = src.path_of("qa") / "model_fill"
    attempts = indexed((r for p in sorted(audit_dir.glob("*.csv")) for r in csv_rows(p)), identity)
    if attempts.keys() != targets.keys() or {r["config_hash"] for r in attempts.values()} != {src.hash}:
        raise ValueError("model audit differs from the requested targets or placement config")
    for rule in pin.get("reviewed_frame_words", []):
        word = rule["reader"], rule["locus_id"], str(rule["word_index"])
        if (rule["frame"], *word) not in attempts:
            raise ValueError(f"{word}: missing reviewed physical frame")
        for (frame, *key), audit in attempts.items():
            if tuple(key) == word and frame != rule["frame"] and audit["result"] != "reviewed word on other physical frame":
                raise ValueError(f"{word}: target searched outside its reviewed physical frame")
    accepted = {k: r for k, r in attempts.items() if r["result"] == "placed"}
    for row in new:
        k = (row["folio"], row["source_reader"], row["line_id"], str(row["source_word_index"]))
        r = accepted.pop(k, None)
        if (r is None or row["box_source"] != name or row["source_config_hash"] != src.hash
                or row["s1_image_id"] != src.page(k[0])["s1_image_id"] or row["transcription_folio"] != targets[k]["folio"]):
            raise ValueError(f"added box lacks matching accepted target/frame/source: {k}")
        # Derive width and height in exactly the same direction as the source table.
        for stage, prefix in [("raw", "frame_"), ("refined", "")]:
            x0, y0, x1, y1 = ast.literal_eval(r[stage])
            if (x0, y0, x1 - x0, y1 - y0) != tuple(row[prefix + c] for c in RECT):
                raise ValueError(f"{k}: {stage} geometry differs from the placement audit")
        if r.get("reviewed_ring_boxes"):
            check_reviewed_ring(after, src, row, r)
        elif r.get("exclusive_resnap") or any(not float(r[s + "_overlap"]) < pin["max_existing_overlap"]
                                               for s in ("raw", "refined")):
            check_reviewed_conflict(after, src, row, r, new)
        if row["coverage_word"] != float(r["ink_ratio"]) or not row["coverage_word"] >= pin["min_ink_ratio"]:
            raise ValueError(f"{k}: inconsistent ink measurement")
    if accepted:
        raise ValueError(f"{len(accepted)} accepted placements missing from L1")
    by_frame = defaultdict(list)
    for row in new:
        by_frame[row["folio"]].append(row)
    for frame, boxes in by_frame.items():
        if any(_overlap(corners(a), corners(b)) >= pin["max_existing_overlap"] for a, b in combinations(boxes, 2)):
            raise ValueError(f"{frame}: two supplemental words overlap above the configured limit")
    return dict(Counter(r["result"] for r in attempts.values()))


def coverage_changes(rows, hashes):
    missing = {tag: {} for tag in hashes}
    for r in rows:
        tag = r["build"]
        k = (r["folio"], r["reader"], r["locus_id"], int(r["word_index"]))
        if r["config_hash"] != hashes[tag] or k in missing[tag]:
            raise ValueError(f"{k}: inconsistent comparison hash or repeated word in {tag}")
        missing[tag][k] = r["reason"]
    old, new = missing["v1"], missing["v2"]
    for k in sorted(old.keys() | new.keys()):
        yield dict(zip(("folio", "reader", "locus_id", "word_index"), k),
                   outcome="gained" if k not in new else "lost" if k not in old else "still missing",
                   baseline_reason=old.get(k, ""), fill_reason=new.get(k, ""),
                   baseline_hash=hashes["v1"], config_hash=hashes["v2"])


def run(before, after):
    retained, added, original_hash = audit_registrations(before, after)
    results = audit_model(after, added)
    directory = after.path_of("qa") / "comparison"
    hashes = {"v1": original_hash, "v2": after.hash}
    changes = list(coverage_changes(csv_rows(directory / "missing_words.csv"), hashes))
    counts = {rd: Counter() for rd in after["glyphs"]["readers"]}
    for row in changes:
        c = counts[row["reader"]]
        c[row["outcome"]] += 1
        if row["baseline_reason"] in BOX_GAPS:
            c["baseline_reader_box_gaps"] += 1
            if row["outcome"] == "gained":
                c["baseline_reader_box_gaps_with_fill_units"] += 1
    # Reconcile the per-word outcomes to the independently aggregated coverage table.
    coverage = indexed(csv_rows(directory / "coverage.csv"), ["build", "reader"])
    if coverage.keys() != {(tag, rd) for tag in hashes for rd in counts}:
        raise ValueError("coverage table does not contain every build and reader")
    for (tag, rd), r in coverage.items():
        remain = counts[rd]["still missing"] + counts[rd]["gained" if tag == "v1" else "lost"]
        if r["config_hash"] != hashes[tag] or int(r["transcribed"]) - int(r["covered"]) != remain:
            raise ValueError(f"{rd}: word outcomes differ from {tag} coverage")
    summary = dict(baseline_hash=original_hash, config_hash=after.hash, retained_boxes=retained,
                   added_boxes=len(added), placement_outcomes=results, reader_word_outcomes=counts)
    with (directory / "fill_word_changes.csv").open("w", newline="", encoding="utf-8") as fh:
        fields = ["folio", "reader", "locus_id", "word_index", "outcome", "baseline_reason", "fill_reason",
                  "baseline_hash", "config_hash"]
        writer = csv.DictWriter(fh, fields)
        writer.writeheader()
        writer.writerows(changes)
    (directory / "fill_audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--after", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(Config.load(args.before), Config.load(args.after)), indent=2))
