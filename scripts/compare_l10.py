"""Measure reader word coverage after recovery and count writing outside transcribed words."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.compare_manuscript import share, summarize, table_rows
from voynich_glyphs.config import Config
from voynich_glyphs.sources.http import sha256_file


def free_writing(cfg, recovery, label_dir, method):
    """Count one segmentation per piece. Validate the L11 source and omit calibration queries."""
    path = recovery / "free_units.parquet"
    source = json.loads((recovery / "run.json").read_text())
    hashes = {"recover_config_hash": source["recover_config_hash"]}
    free = set()
    numbers = 0
    columns = ["folio", "cand_id", "unit_id", "method"]
    for row in table_rows(path, columns, cfg.hash, **hashes):
        if row["method"] == method:
            key = row["folio"], row["cand_id"], row["unit_id"]
            if key in free:
                raise ValueError(f"{path}: duplicate free unit {key}")
            free.add(key)
        elif row["method"] == "folio_number":
            numbers += 1

    with_label = without_label = 0
    label_hash = None
    if (label_dir / "run.json").exists():
        labels = json.loads((label_dir / "run.json").read_text())
        if labels["l10_source"] != source or labels["l10_input_sha256"][path.name] != sha256_file(path):
            raise ValueError(f"{label_dir}: L11 points to a different L10 source")
        label_hash = labels["labels_config_hash"]
        seen = set()
        columns = ["folio", "cand_id", "unit_id", "origin", "suggested_sta", "n_valid"]
        for row in table_rows(label_dir / "suggestions.parquet", columns, cfg.hash,
                              **hashes, labels_config_hash=label_hash):
            if row["origin"] != "free":
                continue
            key = row["folio"], row["cand_id"], row["unit_id"]
            if key not in free or key in seen:
                raise ValueError(f"{label_dir}: unknown or duplicate suggestion {key}")
            seen.add(key)
            if row["suggested_sta"]:
                with_label += 1
            elif row["n_valid"]:
                without_label += 1
        if seen != free:
            raise ValueError(f"{label_dir}: incomplete free-unit suggestion rows")
    return dict(method=method, free_units=len(free), with_suggested_sta=with_label,
                judged_without_suggested_sta=without_label, awaiting_labels=len(free) - with_label - without_label,
                folio_number_units=numbers, labels_config_hash=label_hash)


def compare_l10(cfg, comparison):
    processed = cfg.path_of("processed")
    dest = processed / comparison["output_dir"]
    readers = cfg["glyphs"]["readers"]
    reports = defaultdict(list)
    builds = [("l5", None, None)]
    for run in comparison["recoveries"]:
        directory = processed / run["units"]
        builds.append((run["units"], directory, processed / run["labels"]))

    for name, directory, label_dir in builds:
        rhash = None
        if directory is not None:
            source = json.loads((directory / "run.json").read_text())
            if source["config_hash"] != cfg.hash:
                raise ValueError(f"{directory} has a different pipeline config hash")
            rhash = source["recover_config_hash"]
        meta = dict(build=name, config_hash=cfg.hash, recover_config_hash=rhash, comparison_config_hash=comparison.hash)
        result = summarize(cfg, recover_dir=directory, recover_hash=rhash)
        missing = {(r["reader"], r["locus_id"], r["word_index"]) for r in result["missing_words"]}
        if directory is None:
            baseline_missing = missing
        gained = Counter(key[0] for key in baseline_missing - missing)
        lost = Counter(key[0] for key in missing - baseline_missing)
        for row in result["coverage"]:
            rd = row["reader"]
            reports["coverage"].append(dict(**meta, **row, missing=row["transcribed"] - row["covered"],
                                            gained_since_l5=gained[rd], lost_since_l5=lost[rd],
                                            covered_at_l5_or_build=row["covered"] + lost[rd]))
        for row in result["sections"]:
            for rd in readers:
                denominator, covered = row[f"{rd}_transcribed"], row[f"{rd}_covered"]
                reports["sections"].append(dict(**meta, section=row["section"], reader=rd, transcribed=denominator,
                                                covered=covered, missing=denominator - covered,
                                                coverage=share(covered, denominator)))
        if directory is not None:
            for table in ("missing_words", "missing_loci"):
                reports[table].extend(dict(**meta, **r) for r in result[table])
            reports["free_writing"].append(dict(**meta, **free_writing(cfg, directory, label_dir,
                                                                        comparison["free_method"])))
    dest.mkdir(parents=True, exist_ok=True)
    empty_fields = {
        "missing_words": ["reader", "folio", "locus_id", "word_index", "reason"],
        "missing_loci": ["reader", "folio", "locus_id", "transcribed", "covered", "reason", "missing"],
    }
    # Other stages read the gap inventories while labels are being refreshed.
    with TemporaryDirectory(dir=dest) as tmp:
        for name, rows in reports.items():
            fields = rows[0].keys() if rows else [*meta, *empty_fields[name]]
            staged = Path(tmp) / f"{name}.csv"
            with staged.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            staged.replace(dest / staged.name)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="pipeline configuration matching the saved tables")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--comparison", help="L10 and L11 directories and free-unit method")
    mode.add_argument("--last-words", action="store_true", help="verify additive units against their reviewed baseline")
    args = parser.parse_args()
    cfg = Config.load(args.config)
    if args.last_words:
        from scripts.compare_last_words import compare_last_words

        for row in compare_last_words(cfg):
            print(f"{row['reader']} {row['before']:,} -> {row['after']:,}/{row['transcribed']:,} "
                  f"({row['coverage_after']:.2%})")
    else:
        reports = compare_l10(cfg, Config.load(args.comparison))
        for row in reports["coverage"]:
            print(f"{row['build']} {row['reader']} {row['covered']:,}/{row['transcribed']:,} ({row['coverage']:.2%})")
