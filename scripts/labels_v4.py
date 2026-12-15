"""Compose complete L11 evidence for the final manuscript, judging only unmatched free masks."""

import argparse
import logging
import shutil
from pathlib import Path

import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.config import Config, hash_config
from voynich_glyphs.glyphs.faint_build import read_run, write_json
from voynich_glyphs.images import l0_sha, s1_key
from voynich_glyphs.labels import delta, qa, units
from voynich_glyphs.labels.attachments import _display_box
from voynich_glyphs.labels.run import _crops, _mask_key
from voynich_glyphs.recover.attach import Part, part_hash
from voynich_glyphs.schema import load_schema, stored, write_parquet
from voynich_glyphs.sources.http import sha256_file

log = logging.getLogger(__name__)


def _calls(queries, sources, fresh, provenance, repeats):
    """Keep the original panel and query slot for every vote, even across label layers."""
    needed = {key for row in queries for key in row["call_keys"]}
    calls = {}
    for directory in sources:
        for call in pq.read_table(directory / "calls.parquet").to_pylist():
            if call["call_key"] in needed:
                calls[call["call_key"]] = {**call, **provenance}
    for call in fresh:
        calls[call["call_key"]] = call
    if set(calls) != needed:
        raise ValueError(f"{len(needed - calls.keys())} L11 repeat calls have no evidence")
    for row in queries:
        if len(row["call_keys"]) != repeats or len(row["votes"]) != repeats or row["n_valid"] != repeats:
            raise ValueError(f"Incomplete L11 votes on {row['query_id']}")
        for repeat, key in enumerate(row["call_keys"]):
            call = calls[key]
            if (call["error"] or call["repeat"] != repeat or row["model"] != call["model"]
                    or not 1 <= int(row["query_id"].removeprefix("Q")) <= call["n_queries"]):
                raise ValueError(f"{key}: vote does not match the recorded panel")
    return sorted(calls.values(), key=lambda c: (c["kind"], c["call_key"]))


def _reference_units(cfg, baseline, ids):
    """Historical plants and reference exemplars must retain their ordered S1 masks and labels."""
    cols = ["unit_id", "folio", "word_id", "method", "position", "label", "x_min", "y_min", "x_max", "y_max",
            "region_x0", "region_y0", "region_w", "region_h", "rle"]
    tables = [pq.read_table(c.path_of("glyphs") / "units.parquet", columns=cols,
                            filters=[("unit_id", "in", list(ids))]).sort_by("unit_id") for c in (cfg, baseline)]
    if not tables[0].equals(tables[1]) or len(tables[0]) != len(ids):
        raise ValueError("A planted control or reference no longer has the original L5 mask")


def _checks(cfg, baseline, original, stamp):
    checks = delta._attachment_checks(cfg, baseline, original, stamp)
    # The attachment panel shows both the mask and its recipient box in the S1 image.
    recipients = {r["word_id"] for r in checks}
    cols = ["word_id", "x", "y", "w", "h", "box_x", "box_y", "box_w", "box_h"]
    boxes = []
    for c in (cfg, baseline):
        rows = pq.read_table(c.path_of("words") / "words.parquet", columns=cols,
                             filters=[("word_id", "in", list(recipients))]).to_pylist()
        boxes.append({r["word_id"]: _display_box(r) for r in rows})
    if boxes[0] != boxes[1] or boxes[0].keys() != recipients:
        raise ValueError("An L11 attachment panel has a different recipient box")
    routes = cfg.path_of("processed") / "l10_reviewed/attachment_routes.parquet"
    for row in pq.read_table(routes).to_pylist():
        mask = rle.decode(row["rle"], (row["region_h"], row["region_w"]))
        part = Part(row["word_id"], row["cand_id"], row["region_x0"], row["region_y0"], mask)
        if part_hash(part) != row["part_hash"] or mask.sum() != row["n_px"]:
            raise ValueError("L10 route differs from the original L11 pixel fingerprint")
    return checks


def _bind_routes(cfg, baseline, checks, policy):
    path = cfg.path_of("processed") / "l10_reviewed/run.json"
    if not path.resolve().is_relative_to(cfg.path_of("processed").resolve()):
        raise ValueError("The reviewed L10 run must be owned by this build")
    reviewed = read_run(path.parent)
    record = reviewed["attachment_review"]
    evidence = policy["attachment_review"].get("table", "l11/attachment_checks.parquet")
    if record["table"] != evidence or reviewed["config_hash"] != cfg.hash:
        raise ValueError("Reviewed L10 uses a different attachment policy")
    record.update(table_sha256=sha256_file(cfg.path_of("processed") / evidence),
                  labels_config_hashes=sorted({r["labels_config_hash"] for r in checks}))
    reviewed["attachment_review_source"] = str((cfg.path_of("processed") / evidence).relative_to(cfg.root))
    write_json(path.resolve(), reviewed)
    qa = path.parent / "qa"
    qa.mkdir(exist_ok=True)
    lines = ["# Reviewed L10 attachment routing", "", f"Pipeline `{cfg.hash}`. "
             f"All {len(checks):,} attachment decisions match the reviewed v3 S1 part and recipient.", "",
             "| Route | Parts | Pixels |", "|---|---:|---:|"]
    lines.extend(f"| {k} | {v['parts']:,} | {v['pixels']:,} |" for k, v in record["routes"].items())
    archive = baseline.path_of("processed") / "l10_reviewed/qa"
    shutil.copytree(archive, qa / "v3", dirs_exist_ok=True)
    lines += ["", "The v3 report and its examples in [v3/](v3/report.md) document the original review."]
    (qa / "report.md").write_text("\n".join(lines) + "\n")


def _match_free(cfg, baseline, quality, reviewed, lc, protocol, original_run, layer, recovery, current):
    side = quality.path_of("processed") / layer
    prior = read_run(side)
    side_masks = quality.path_of("processed") / recovery / "free_units.parquet"
    if sha256_file(side_masks) != prior["l10_input_sha256"][side_masks.name]:
        raise ValueError("Source free masks changed after voting")

    repeats = lc["model"]["repeats"]
    prior_units = units.load_free_units(quality, lc, recovery)
    prior_votes = delta._read_votes(side, cfg.pilot_folios, prior, repeats)
    reused, missing, _ = delta.partition(current, prior_units, prior_votes)
    from_quality = len(reused)
    changed_from_quality = {u["unit_id"]: u for u in missing}
    # A new current partition can reinstate a mask from v3 or match a mask in the other stage.
    if missing:
        root = cfg.path_of("processed")
        others = [(baseline, layer, recovery, original_run)]
        if reviewed:
            others.append((cfg, "l11", "l10", read_run(root / "l11")))
        else:
            others.append((quality, "l11_reviewed", "l10_reviewed", read_run(side.parent / "l11_reviewed")))
        for other, label_layer, input_layer, run_info in others:
            if not missing:
                break
            if other != baseline and run_info["unit_protocol_hash"] != protocol:
                raise ValueError("Different label protocol on alternative free-unit evidence")
            directory = other.path_of("processed") / label_layer
            path = directory.parent / input_layer / "free_units.parquet"
            if sha256_file(path) != run_info["l10_input_sha256"][path.name]:
                raise ValueError(f"{path}: free masks changed after voting")
            inherited, missing, _ = delta.partition(
                missing, units.load_free_units(other, lc, input_layer),
                delta._read_votes(directory, cfg.pilot_folios, run_info, repeats))
            reused.update(inherited)

    return reused, missing, changed_from_quality, from_quality


def _qa(cfg, lc, output, original, side, free, changed_from_quality, missing, fresh, crops, plants, refs, outcomes):
    repeats = lc["model"]["repeats"]
    qdir = output / "qa"
    qdir.mkdir(exist_ok=True)
    shutil.copyfile(original / "qa/reference.png", qdir / "reference.png")
    shutil.copytree(original / "qa", qdir / "v3", dirs_exist_ok=True)
    shutil.copytree(side / "qa", qdir / "quality", dirs_exist_ok=True)
    lines = [f"# {output.name} label evidence", "", f"Pipeline `{cfg.hash}`. "
             f"{len(free) - len(missing):,} of {len(free):,} free masks reused complete judgments on identical S1 pixels. "
             f"The remaining {len(missing):,} masks used {len(fresh)} repeated panel requests. "
             f"{plants} planted controls and {refs} reference exemplars retained their original masks.",
             "", "| Majority outcome | Free masks |", "|---|---:|",
             *(f"| {k} | {n:,} |" for k, n in sorted(outcomes.items())), "",
             "The [v3 report](v3/report.md) includes the original controls and crops. "
             "The quality/ sheets show the side build’s changed masks."]
    sample = qa._class_examples([r for r in free if r["unit_id"] in changed_from_quality],
                                lc["qa"]["examples_per_class"])
    crops.update(_crops(cfg, lc, [changed_from_quality[r["unit_id"]] for r in sample if r["unit_id"] not in crops]))
    sheets = qa._sheets(qdir, "changed", sample, lambda r: crops[r["unit_id"]], lc["qa"],
                        lambda r: (f'{r["folio"]} · {r["verdict"]} · {qa._majority(r, repeats)}', r["unit_id"]))
    if sheets:
        lines += ["", "Changed final masks on native S1", "", qa._links(sheets)]
    (qdir / "report.md").write_text("\n".join(lines) + "\n")


def run(cfg, reviewed=False, cache_only=False):
    sources = cfg["composition"]["sources"]
    baseline, quality = (Config.load(cfg.root / sources[key], root=cfg.root) for key in ("v3", "quality"))
    root = cfg.path_of("processed")
    if any(root.resolve().is_relative_to(src.path_of("processed").resolve()) for src in (baseline, quality)):
        raise ValueError("The L11 output would overwrite a source build")
    layer = "l11_reviewed" if reviewed else "l11"
    recovery = "l10_reviewed" if reviewed else "l10"
    name = "labels_reviewed.yaml" if reviewed else "labels.yaml"
    policy = Config.load(cfg.path_of("interim") / "live" / name)
    original_policy = Config.load(baseline.path_of("interim") / "live" / name)
    lc = policy.data
    model = lc["model"]
    repeats = model["repeats"]
    if model["backend"] != "codex_exec" or not 1 <= model["max_workers"] <= 2:
        raise ValueError("L11 requires codex_exec with at most two workers")
    if {k: v for k, v in lc.items() if k != "paths"} != {
            k: v for k, v in original_policy.data.items() if k != "paths"}:
        raise ValueError("Different voting policy from the original L11 evidence")
    for folio in cfg.pilot_folios:
        if len({l0_sha(c)[s1_key(c, folio)] for c in (cfg, baseline, quality)}) != 1:
            raise ValueError(f"{folio}: original votes describe different S1 scans")

    original = baseline.path_of("processed") / layer
    side = quality.path_of("processed") / layer
    output = root / layer
    prior, original_run = read_run(side), read_run(original)
    reference = original / "qa/reference.png"
    protocol = hash_config({"reference_sha256": sha256_file(reference), "batch": lc["batch"], "model": model,
                            "units": lc["units"], "prompt": lc["prompts"]["units"]})
    if (prior["unit_protocol_hash"] != protocol or prior["config_hash"] != quality.hash or prior["cache_only"]
            or original_run["labels_config_hash"] != original_policy.hash
            or prior["model"] != f'{model["backend"]}:{model["name"]}'):
        raise ValueError("Original L11 protocol differs from the requested model or reference")
    for rel, digest in prior["baseline_sha256"].items():
        if sha256_file(original / rel) != digest:
            raise ValueError(f"{original / rel}: source L11 evidence changed")
    stage = root / recovery
    source = read_run(stage)
    if source["config_hash"] != cfg.hash:
        raise ValueError("L10 geometry belongs to another config")
    hashes = {f: sha256_file(stage / f) for f in original_run["l10_input_sha256"]}
    stamp = dict(layer_version=lc["layer_version"], config_hash=cfg.hash, labels_config_hash=policy.hash,
                 recover_config_hash=source["recover_config_hash"])
    current = units.load_free_units(cfg, lc, recovery)
    if any(u["recover_config_hash"] != stamp["recover_config_hash"] for u in current):
        raise ValueError("Free masks disagree with their recovery run")
    reused, missing, changed_from_quality, from_quality = _match_free(
        cfg, baseline, quality, reviewed, lc, protocol, original_run, layer, recovery, current)

    plants = pq.read_table(original / "suggestions.parquet", filters=[("origin", "=", "planted")]).to_pylist()
    refs = pq.read_table(original / "references.parquet").to_pylist()
    _reference_units(cfg, baseline, {r["unit_id"] for r in refs + plants})
    classes = {r["label"]: r["eva"] for r in refs}
    votes, fresh, crops = {}, [], {}
    if missing:
        votes, fresh, crops = delta.judge_changed(cfg, lc, missing, reference, classes, stamp, prior["model"], cache_only)
    free = [dict(reused[u["unit_id"]], **stamp, unit_id=u["unit_id"]) if u["unit_id"] in reused
            else votes[u["unit_id"]] for u in current]
    checks = [] if reviewed else _checks(cfg, baseline, original, stamp)
    suggestions = free + [{**r, **stamp} for r in plants]
    evidence = [c.path_of("processed") / suffix for c in (baseline, quality) for suffix in ("l11", "l11_reviewed")]
    if reviewed:
        evidence.append(root / "l11")
    calls = _calls(checks + suggestions, evidence, fresh, stamp, repeats)
    log.info("%d new model calls (answers not yet in the cache)", sum(not c["cached"] for c in fresh))
    if any(sha256_file(stage / f) != digest for f, digest in hashes.items()):
        raise ValueError("L10 inputs changed during voting")
    for table, rows in (("suggestions", suggestions), ("attachment_checks", checks), ("calls", calls),
                        ("references", [{**r, **stamp} for r in refs])):
        schema = load_schema(cfg.path_of("schemas") / f"l11_{table}.v1.json")[0]
        write_parquet(stored(rows), schema, output / f"{table}.parquet")

    outcomes = delta._counts(free)
    _qa(cfg, lc, output, original, side, free, changed_from_quality, missing, fresh, crops,
        len(plants), len(refs), outcomes)
    meta = {**stamp, "model": prior["model"], "cache_only": cache_only, "unit_protocol_hash": protocol,
            "l10_source": source, "l10_input_sha256": hashes, "free": len(free), "planted": len(plants),
            "attached_parts": len(checks), "inherited_quality": from_quality, "inherited_other": len(reused) - from_quality,
            "changed_queries": len(missing),
            "changed_from_quality": sorted(changed_from_quality), "repeat_requests": len(fresh),
            "calls": len(calls), "answered_calls": len(calls),
            "complete_votes": len(free), "after_counts": outcomes,
            "source_quality": str(side.relative_to(cfg.root)), "source_sha256": {
                f: sha256_file(side / f) for f in ("run.json", "suggestions.parquet", "calls.parquet")}}
    if reviewed:
        rel = Path(lc["comparison_dir"]) / "free_units.parquet"
        old = {_mask_key(r) for r in units.load_free_units(cfg, lc, lc["comparison_dir"])}
        meta.update(comparison={"input": str(rel), "sha256": sha256_file(root / rel)},
                    new_free_unit_ids=[u["unit_id"] for u in current if _mask_key(u) not in old],
                    attachment_review_enabled=False, l10_dir=recovery)
    else:
        rc = Config.load(cfg.path_of("interim") / "live/recover_reviewed.yaml")
        _bind_routes(cfg, baseline, checks, rc)
    write_json(output / "run.json", meta)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--reviewed", action="store_true")
    parser.add_argument("--cache-only", action="store_true", help="require complete evidence; refuse cache misses")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    summary = run(Config.load(args.config), args.reviewed, args.cache_only)
    print(f"{summary['free']:,} free masks")
