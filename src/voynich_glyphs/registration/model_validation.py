"""Evaluate model L1 boxes against identity-matched refits and report L2/L6 proxies.

    python -m voynich_glyphs.registration.model_validation --config configs/manuscript_modelboxes.yaml --downstream

The optional downstream rebuild runs the standard L2–L6 CLIs on the accumulated L1 build.
Per-word comparisons and page totals go to paths.qa/model_validation/.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from collections import defaultdict
from statistics import median

import pyarrow.parquet as pq

from voynich_glyphs.config import Config
from voynich_glyphs.registration.boxes import normalise
from voynich_glyphs.registration.model_geometry import iou
from voynich_glyphs.registration.model_tables import Target, load_targets, write_lock
from voynich_glyphs.sources.http import sha256_file


def _corners(row: dict) -> tuple[float, float, float, float]:
    return row["x"], row["y"], row["x"] + row["w"], row["y"] + row["h"]


def _reference_links(targets: list[Target], ref: list[dict], bridge: str, drop: str) -> dict:
    """Keep reading-consistent IT links, then match unique residual readings without consulting geometry.

    The refitted zodiac page has some curved-line words assigned to adjacent label loci. The XML
    retains each box's IT reading. It can disambiguate these cases independently of the model.
    """
    bridge_words = {(t.reader, t.locus_id, t.word_index): normalise(t.text, drop)
                    for t in targets if t.reader == bridge}
    links = {}
    linked = defaultdict(list)
    for r in ref:
        key = (bridge, r["it_locus_id"], r["it_word_index"])
        if key in bridge_words and normalise(r["box_text"], drop) == bridge_words[key]:
            linked[key].append(r)
    for key, candidates in linked.items():
        if len(candidates) == 1:
            links[key] = (candidates[0], "existing_link")
    used = {r["box_index"] for r, _ in links.values()}
    unmatched_tokens, unmatched_boxes = defaultdict(list), defaultdict(list)
    for key, text in bridge_words.items():
        if key not in links and text:
            unmatched_tokens[text].append(key)
    for r in ref:
        if r["box_index"] not in used:
            unmatched_boxes[normalise(r["box_text"], drop)].append(r)
    for text, keys in unmatched_tokens.items():
        candidates = unmatched_boxes[text]
        if len(candidates) == len(keys) == 1:
            links[keys[0]] = (candidates[0], "unique_residual_reading")
        elif candidates:
            links.update((key, (None, "ambiguous")) for key in keys)
    return links


def compare_words(folio: str, targets: list[Target], boxes: list[dict], ref: list[dict] | None,
                  bridge: str, drop: str, threshold: float, version: str, config_hash: str) -> tuple[list[dict], dict]:
    """Score paired words in S1 and keep every transcription target in the denominator inventory."""
    predicted = {(r["source_reader"], r["line_id"], r["source_word_index"]): r for r in boxes}
    target_keys = {(t.reader, t.locus_id, t.word_index) for t in targets}
    if len(predicted) != len(boxes) or predicted.keys() - target_keys:
        raise ValueError(f"{folio}: model boxes contain duplicate or unknown target identities")
    reference = _reference_links(targets, ref or [], bridge, drop)
    rows = []
    stamp = {"folio": folio, "layer_version": version, "config_hash": config_hash}
    for t in targets:
        key = (t.reader, t.locus_id, t.word_index)
        model = predicted.get(key)
        fitted, status = reference.get(key, (None, "absent" if ref is not None else "not_evaluated"))
        overlap = iou(_corners(model), _corners(fitted)) if model and fitted else None
        rows.append({**stamp, "source_reader": t.reader, "locus_id": t.locus_id, "word_index": t.word_index,
                     "locus_type": t.locus_type, "found": model is not None,
                     "model_box_index": model["box_index"] if model else None,
                     "reference_status": status, "reference_box_index": fitted["box_index"] if fitted else None,
                     "iou": overlap})

    scored = [r for r in rows if r["reference_box_index"] is not None]
    observed = [r["iou"] for r in scored if r["iou"] is not None]
    all_scores = [r["iou"] if r["found"] else 0. for r in scored]
    passing = sum(v >= threshold for v in observed)
    summary = {**stamp, "target_words": len(targets), "found": len(predicted), "missing": len(targets) - len(predicted),
               "reference_boxes": len(ref) if ref is not None else None, "uniquely_referenced": len(scored),
               "reference_relinked": sum(r["reference_status"] == "unique_residual_reading" for r in rows),
               "ambiguous_reference": sum(r["reference_status"] == "ambiguous" for r in rows),
               "no_reference": sum(r["reference_status"] == "absent" for r in rows) if ref is not None else None,
               "found_with_unique_reference": len(observed), "iou_threshold": threshold, "iou_passing": passing,
               "median_iou_found": median(observed) if observed else None,
               "share_passing_found": passing / len(observed) if observed else None,
               "median_iou_missing_as_zero": median(all_scores) if all_scores else None,
               "share_passing_missing_as_zero": passing / len(scored) if scored else None}
    return rows, summary


def _rows(cfg: Config, path_key: str, filename: str, folio: str) -> list[dict]:
    rows = pq.read_table(cfg.path_of(path_key) / filename, filters=[("folio", "=", folio)]).to_pylist()
    if any(r["config_hash"] != cfg.hash for r in rows):
        raise ValueError(f"{folio}: {path_key}/{filename} has another config hash; rebuild the layer")
    return rows


def downstream_proxies(cfg: Config, folio: str, boxes: list[dict]) -> dict:
    def measured_words(layer: str) -> list[dict]:
        if not boxes and not (cfg.path_of(layer) / "words.parquet").exists():
            return []
        return _rows(cfg, layer, "words.parquet", folio)

    words = measured_words("words")
    agreement = measured_words("agreement")
    current = {r["box_index"]: tuple(r[k] for k in ("x", "y", "w", "h")) for r in boxes}
    measured = {r["box_index"]: tuple(r[f"box_{k}"] for k in ("x", "y", "w", "h")) for r in words}
    if current != measured or {r["word_id"] for r in agreement} - {r["word_id"] for r in words}:
        raise ValueError(f"{folio}: downstream tables differ from current L1 geometry; rerun with --downstream")

    all_readers = [r for r in agreement if r["method_b"] == "all"]
    positions = sum(r["n_a"] for r in all_readers)
    agree = sum(r["n_same_family"] for r in all_readers)
    one_to_one = {rd: sum(r[f"{rd.lower()}_alignment"] == "1:1" for r in words) for rd in cfg["words"]["readers"]}
    return {"l2_words": len(words), "l2_one_to_one": one_to_one,
            "l2_one_to_one_share": {rd: n / len(words) if words else None for rd, n in one_to_one.items()},
            "l6_comparable_words": len(all_readers), "l6_positions": positions, "l6_agree": agree,
            "l6_agreement_share": agree / positions if positions else None}


def validate(cfg: Config, rebuild: bool) -> None:
    v = cfg["model_boxes"]["validation"]
    pages = pq.read_table(cfg.path_of("registration") / "box_pages.parquet").to_pylist()
    if any(p["config_hash"] != cfg.hash for p in pages):
        raise ValueError("model L1 pages have a different config hash")
    if rebuild:
        for module in ["words", "ink", "strokes", "glyphs"]:
            subprocess.run([sys.executable, "-m", f"voynich_glyphs.{module}", "--config", str(cfg.path)], check=True)
    ref_file = cfg.root / v["reference_boxes"]
    if {p["folio"] for p in pages}.intersection(v["folios"]) and sha256_file(ref_file) != v["reference_sha256"]:
        raise ValueError(f"{ref_file}: fitted reference checksum differs from the validation config")

    summaries, per_word = [], []
    for p in pages:
        folio = p["folio"]
        boxes = _rows(cfg, "registration", "boxes.parquet", folio)
        if p["n_boxes"] != len(boxes):
            raise ValueError(f"{folio}: L1 box count differs between page and word tables")
        ref = None
        if folio in v["folios"]:
            ref = pq.read_table(ref_file, filters=[("folio", "=", folio)]).to_pylist()
            if not ref:
                raise ValueError(f"{ref_file}: no fitted boxes for validation page {folio}")
        rows, summary = compare_words(folio, load_targets(cfg, folio), boxes, ref,
                                      cfg["registration"]["boxes"]["bridge_reader"],
                                      cfg["registration"]["boxes"]["link"]["drop_chars"], v["iou_threshold"],
                                      p["layer_version"], cfg.hash)
        summary.update(downstream_proxies(cfg, folio, boxes))
        summaries.append(summary)
        per_word.extend(rows)
        print(json.dumps(summary))

    out = cfg.path_of("qa") / "model_validation"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "words.csv").open("w", newline="", encoding="utf-8") as fh:
        if per_word:
            writer = csv.DictWriter(fh, fieldnames=list(per_word[0]))
            writer.writeheader()
            writer.writerows(per_word)
    (out / "pages.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--downstream", action="store_true", help="rebuild L2–L6 from all completed L1 pages first")
    args = ap.parse_args(argv)
    cfg = Config.load(args.config)
    # L2–L6 read the current upstream paths. Keep one L1 generation active throughout the build.
    with write_lock(cfg):
        validate(cfg, args.downstream)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
