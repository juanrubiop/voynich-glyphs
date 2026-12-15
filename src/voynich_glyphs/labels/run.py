"""L11 inputs, batched image judging, provenance tables and QA."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from itertools import batched, groupby

from voynich_glyphs.config import Config, hash_config
from voynich_glyphs.coverage.llm import Judge
from voynich_glyphs.images import load_s1
from voynich_glyphs.labels import attachments, judging, qa, units
from voynich_glyphs.schema import load_schema, stored, write_parquet
from voynich_glyphs.sources.http import sha256_file

log = logging.getLogger(__name__)


def _key(row):
    if "unit_id" in row:
        return row["unit_id"]
    return row["folio"], row["cand_id"], row["word_id"]


def _crops(cfg, lc, rows):
    """Load each checksummed S1 canvas once, including foldouts shared by several folios."""
    def canvas(row):
        return cfg.page(row["folio"])["s1_image_id"]

    crops = {}
    for _, group in groupby(sorted(rows, key=canvas), key=canvas):
        items = list(group)
        rgb = load_s1(cfg, items[0]["folio"])
        for row in items:
            key = _key(row)
            if key in crops:
                raise ValueError(f"Duplicate query or reference: {key}")
            if "unit_id" in row:
                crops[key] = units.unit_crop(row, rgb, lc)
            else:
                crops[key] = attachments.attachment_crop(rgb, row, lc)
    return crops


def _mask_key(r):
    """Same L9 candidate and S1 footprint, independent of L10 version, position and unit ID."""
    return (r["folio"], r["cand_id"], r["method"], r["x_min"], r["y_min"], r["x_max"], r["y_max"],
            r["region_x0"], r["region_y0"], r["region_w"], r["region_h"], tuple(r["rle"]))


def _unit_batches(free, plants, previous, opts):
    size, seed = opts["size"], opts["seed"]
    if previous is None:
        return list(judging.mix_plants(free, plants, size, seed)), None

    unmatched = {_mask_key(row): row for row in free}
    if len(unmatched) != len(free):
        raise ValueError("Duplicate free masks in selected L10 build")
    # Keep every surviving query in its old batch, including plants and the short final batch.
    # The cache uses the actual rendered panel bytes, prompt, schema and model parameters.
    replay = [unmatched.pop(_mask_key(old), None) for old in previous]
    batches = []
    for batch in judging.mix_plants(replay, plants, size, seed):
        kept = [row for row in batch if row is not None]
        if kept:
            batches.append(kept)
    new = list(unmatched.values())
    batches.extend(judging.mix_plants(new, [], size, seed))
    return batches, {row["unit_id"] for row in new}


def _batches(lc, unit_batches, pairs, reference, classes, crops):
    opts = lc["batch"]
    unit_choices = sorted(classes) + list(judging.FREE_CHOICES)
    for rows in unit_batches:
        images = [crops[_key(r)] for r in rows]
        yield "units", rows, judging.panel(images, opts, True, reference), unit_choices
    for rows in batched(pairs, opts["size"]):
        images = [crops[_key(r)] for r in rows]
        yield "attachments", rows, judging.panel(images, opts, False), judging.ATTACHMENT_CHOICES


def vote_result(answers, repeats):
    votes = [answers[i][0] for i in range(repeats) if answers[i][0] is not None]
    return {"votes": votes, "n_valid": len(votes), "query_id": answers[0][2],
            "call_keys": [answers[i][1] for i in range(repeats)], "verdict": judging.majority(votes, repeats)}


def suggestion(row, result, classes):
    sta = result["verdict"] if result["verdict"] in classes else None
    return {**result, **{k: row[k] for k in ("folio", "unit_id", "cand_id", "word_id", "origin")},
            "expected_sta": row["label"], "suggested_sta": sta,
            "suggested_family": sta[0] if sta else None,
            "suggested_member": sta[1:] if sta else None, "suggested_eva": classes.get(sta)}


def run(cfg: Config, lc: dict, cache_only=False):
    model = lc["model"]
    if model["backend"] != "codex_exec" or model["name"] != "gpt-6.2-sol":
        raise ValueError("L11 uses gpt-6.2-sol through the plan-billed codex_exec backend")
    processed = cfg.path_of("processed")
    out = processed / lc.get("output_dir", "l11")
    if cache_only:
        out = out / "cache_only"
    l10 = processed / lc.get("l10_dir", "l10")
    check_attachments = lc["attachments"].get("enabled", True)
    input_paths = [l10 / "run.json", l10 / "free_units.parquet"]
    if check_attachments:
        input_paths.append(l10 / "attachments.parquet")
    input_hashes = {p.name: sha256_file(p) for p in input_paths}
    source = json.loads((l10 / "run.json").read_text())
    if source["config_hash"] != cfg.hash:
        raise ValueError("L10 run and requested pipeline config differ")
    base = {"layer_version": lc["layer_version"], "config_hash": cfg.hash, "labels_config_hash": hash_config(lc),
            "recover_config_hash": source["recover_config_hash"]}
    free, plants, refs, classes = units.prepare_units(cfg, lc)
    previous = None
    comparison_meta = {}
    if directory := lc.get("comparison_dir"):
        previous_path = processed / directory / "free_units.parquet"
        previous_hash = sha256_file(previous_path)
        previous = units.load_free_units(cfg, lc, directory)
        if sha256_file(previous_path) != previous_hash:
            raise ValueError("Comparison L10 changed while L11 was reading its inputs")
        comparison_meta = {"input": str(previous_path.relative_to(processed)), "sha256": previous_hash}
    unit_batches, new_ids = _unit_batches(free, plants, previous, lc["batch"])
    pairs = attachments.load_attachments(cfg, lc) if check_attachments else []
    if any(sha256_file(p) != input_hashes[p.name] for p in input_paths):
        raise ValueError("L10 changed while L11 was reading its inputs. Rerun on the new snapshot.")
    if any(r["recover_config_hash"] != base["recover_config_hash"] for r in free + pairs):
        raise ValueError("L10 input rows and run metadata differ")
    log.info("Preparing %d free units, %d planted units, %d exemplars and %d attached parts",
             len(free), len(plants), len(refs), len(pairs))
    crops = _crops(cfg, lc, free + plants + refs + pairs)
    reference = units.reference_sheet(refs, crops, lc)
    jobs = _batches(lc, unit_batches, pairs, reference, classes, crops)
    judge = Judge(lc, cfg.root, dry_run=cache_only)
    repeats = model["repeats"]
    size = lc["batch"]["size"]
    totals = repeats * (len(unit_batches) + (len(pairs) + size - 1) // size)
    records = defaultdict(dict)
    calls = []
    for kind, rows, repeat, call in judging.judge_batches(judge, jobs, lc):
        for i, row in enumerate(rows):
            query_id = f"Q{i + 1}"
            vote = (call["parsed"] or {}).get(query_id)
            records[_key(row)][repeat] = (vote, call["key"], query_id)
        calls.append({**base, "kind": kind, "repeat": repeat, "call_key": call["key"],
                      "n_queries": len(rows), "model": call.get("answered_by", judge.label),
                      "cached": call["cached"], "error": call["error"]})
        if len(calls) % model["max_workers"] == 0 or len(calls) == totals:
            log.info("%d/%d calls", len(calls), totals)

    def tally(row):
        return {**base, "model": judge.label, **vote_result(records[_key(row)], repeats)}

    suggestions = [suggestion(row, tally(row), classes) for row in free + plants]
    checks = []
    for row in pairs:
        result = tally(row)
        part = {k: row[k] for k in ("folio", "cand_id", "word_id", "part_hash", "source_status", "n_px")}
        checks.append({**result, **part, "decision": judging.attachment_decision(result["votes"], repeats)})
    references = [{**base, **{k: r[k] for k in ("folio", "word_id", "unit_id", "position", "label", "eva")}}
                  for r in refs]
    calls.sort(key=lambda r: (r["kind"], r["call_key"]))
    tables = {"references": references, "suggestions": suggestions, "attachment_checks": checks, "calls": calls}
    for name, rows in tables.items():
        schema = load_schema(cfg.path_of("schemas") / f"l11_{name}.v1.json")[0]
        write_parquet(stored(rows), schema, out / f"{name}.parquet")

    def get_crop(r):
        return crops[_key(r)]

    free_suggestions = suggestions[:len(free)]
    new_suggestions = ([r for r in free_suggestions if r["unit_id"] in new_ids]
                       if new_ids is not None else None)
    report = qa.write_report(out, lc, cfg.hash, base["labels_config_hash"], free_suggestions,
                             suggestions[len(free):], checks, get_crop, get_crop, classes,
                             new_free_rows=new_suggestions)
    reference.save(report.parent / "reference.png")
    meta = {**base, "model": judge.label, "cache_only": cache_only, "l10_source": source,
            "l10_input_sha256": input_hashes,
            "free": len(free), "planted": len(plants), "attached_parts": len(checks), "calls": len(calls),
            "answered_calls": sum(c["error"] is None for c in calls)}
    if new_ids is not None:
        meta.update(l10_dir=lc.get("l10_dir", "l10"), comparison=comparison_meta,
                    new_free_unit_ids=sorted(new_ids), attachment_review_enabled=check_attachments)
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    return report
