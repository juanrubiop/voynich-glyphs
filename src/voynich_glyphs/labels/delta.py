"""Re-judge changed free-unit masks against the original reviewed L11 reference sheet."""

import argparse
import json
import logging
from collections import Counter, defaultdict

import pyarrow.parquet as pq
from PIL import Image

from voynich_glyphs.config import Config, hash_config
from voynich_glyphs.coverage.llm import Judge
from voynich_glyphs.images import l0_sha, s1_key
from voynich_glyphs.labels import judging, qa, units
from voynich_glyphs.labels.run import _batches, _crops, _mask_key, suggestion, vote_result
from voynich_glyphs.schema import load_schema, stored, write_parquet
from voynich_glyphs.sources.http import sha256_file

log = logging.getLogger(__name__)


def partition(current, previous, prior_votes):
    """Match exact crop bounds and encoded S1 pixels, including units with renumbered positions."""
    by_id = {r["unit_id"]: r for r in prior_votes}
    if set(by_id) != {r["unit_id"] for r in previous} or len(by_id) != len(prior_votes):
        raise ValueError("Baseline free units and L11 suggestions differ")
    by_mask = {_mask_key(r): by_id[r["unit_id"]] for r in previous}
    if len(by_mask) != len(previous) or len({_mask_key(r) for r in current}) != len(current):
        raise ValueError("Duplicate free masks")
    inherited, changed = {}, []
    for row in current:
        vote = by_mask.pop(_mask_key(row), None)
        if vote is None:
            changed.append(row)
        else:
            inherited[row["unit_id"]] = vote
    return inherited, changed, list(by_mask.values())


def _counts(rows):
    return dict(Counter("sta_member" if r["suggested_sta"] else r["verdict"] for r in rows))


def _read_votes(directory, pages, meta, repeats):
    rows = pq.read_table(directory / "suggestions.parquet",
                         filters=[("origin", "=", "free"), ("folio", "in", list(pages))]).to_pylist()
    fields = ("config_hash", "labels_config_hash", "recover_config_hash", "model")
    if any(r["n_valid"] != repeats or any(r[k] != meta[k] for k in fields) for r in rows):
        raise ValueError(f"{directory}: partial votes or votes from another run")
    return rows


def _reviewed_matches(cfg, lc, changed, protocol_hash):
    """Reuse completed side-reviewed votes where the original unreviewed build had no match."""
    directory = cfg.path_of("processed") / "l11_reviewed"
    reviewed = json.loads((directory / "run.json").read_text())
    l10 = cfg.path_of("processed") / "l10_reviewed/free_units.parquet"
    if (reviewed["config_hash"] != cfg.hash or reviewed["cache_only"] or reviewed["unit_protocol_hash"] != protocol_hash
            or reviewed["l10_input_sha256"][l10.name] != sha256_file(l10)):
        raise ValueError("Reviewed suggestions use different masks, model or reference")
    masks = units.load_free_units(cfg, lc, "l10_reviewed")
    votes = _read_votes(directory, cfg.pilot_folios, reviewed, lc["model"]["repeats"])
    reused, remaining, _ = partition(changed, masks, votes)
    evidence = {name: sha256_file(directory / name) for name in ("run.json", "suggestions.parquet")}
    return reused, remaining, evidence


def _attachment_checks(cfg, baseline, old_dir, provenance):
    """Carry the baseline decisions only when the reviewed part footprints and recipients match."""
    pages = [("folio", "in", cfg.pilot_folios)]
    source = pq.read_table(old_dir / "attachment_checks.parquet", filters=pages)
    path = cfg.path_of("processed") / "l10_reviewed/attachment_routes.parquet"
    keys = ["folio", "cand_id", "word_id", "part_hash", "n_px", "votes"]
    routes = pq.read_table(path, columns=keys)
    sort = [("folio", "ascending"), ("cand_id", "ascending"), ("word_id", "ascending")]
    if not routes.sort_by(sort).equals(source.select(keys).sort_by(sort)):
        raise ValueError("Reviewed attachments differ from baseline L11 evidence")
    for pipeline, expected in ((cfg, routes), (baseline, source)):
        props = pq.read_table(pipeline.path_of("processed") / "l10/attachments.parquet",
                              columns=["folio", "cand_id", "word_ids"], filters=pages)
        destinations = {(r["folio"], r["cand_id"], w) for r in props.to_pylist() for w in r["word_ids"]}
        recipients = set(zip(expected["folio"].to_pylist(), expected["cand_id"].to_pylist(),
                             expected["word_id"].to_pylist(), strict=True))
        if destinations != recipients:
            raise ValueError("Unreviewed recipient IDs differ from recorded attachments")
    return [{**r, **provenance} for r in source.to_pylist()]


def judge_changed(cfg, lc, changed, reference_path, classes, provenance, model, cache_only):
    """Request only the unmatched query masks, retaining their panel slots and repeated call keys."""
    judge = Judge(lc, cfg.root, dry_run=cache_only)
    if judge.label != model:
        raise ValueError("Model changed since the original votes")
    repeats = lc["model"]["repeats"]
    batches = list(judging.mix_plants(changed, [], lc["batch"]["size"], lc["batch"]["seed"]))
    expected = len(batches) * repeats
    log.info("Judging %d changed masks in %d repeat calls", len(changed), expected)
    crops = _crops(cfg, lc, changed)
    records, calls = defaultdict(dict), []
    with Image.open(reference_path) as reference:
        jobs = _batches(lc, batches, [], reference, classes, crops)
        for kind, rows, repeat, call in judging.judge_batches(judge, jobs, lc):
            for i, row in enumerate(rows, start=1):
                slot = f"Q{i}"
                records[row["unit_id"]][repeat] = ((call["parsed"] or {}).get(slot), call["key"], slot)
            calls.append({**provenance, "kind": kind, "repeat": repeat, "call_key": call["key"],
                          "n_queries": len(rows), "model": call.get("answered_by", judge.label),
                          "cached": call["cached"], "error": call["error"]})
            log.info("%d/%d changed-mask repeat calls", len(calls), expected)

    votes = {}
    for row in changed:
        uid = row["unit_id"]
        result = {**provenance, "model": model, **vote_result(records[uid], repeats)}
        votes[uid] = suggestion(row, result, classes)
    return votes, calls, crops


def run(cfg, baseline, cache_only=False, unreviewed=False):
    layer = "l11" if unreviewed else "l11_reviewed"
    old_dir = baseline.path_of("processed") / layer
    output = cfg.path_of("processed") / layer
    if output.resolve() == old_dir.resolve():
        raise ValueError("The side output would overwrite the baseline")
    if cache_only:
        output /= "cache_only"
    name = "labels.yaml" if unreviewed else "labels_reviewed.yaml"
    label_cfg = Config.load(baseline.path_of("interim") / "live" / name)
    lc = label_cfg.data.copy()
    lc.setdefault("l10_dir", "l10")
    prior = json.loads((old_dir / "run.json").read_text())
    if (prior["config_hash"], prior["labels_config_hash"]) != (baseline.hash, label_cfg.hash) or prior["cache_only"]:
        raise ValueError("Original L11 settings differ from saved votes")
    old_l10 = baseline.path_of("processed") / lc["l10_dir"]
    if sha256_file(old_l10 / "free_units.parquet") != prior["l10_input_sha256"]["free_units.parquet"]:
        raise ValueError("Original free-unit table changed since its L11 run")
    settings = cfg["build"]["labels"]
    if settings["backend"] != lc["model"]["backend"] or settings["backend"] != "codex_exec":
        raise ValueError("The comparison requires the original plan-billed judge")
    if not 1 <= settings["max_workers"] <= 2:
        raise ValueError("The changed-mask review supports at most two workers")
    lc["model"] = dict(lc["model"], max_workers=settings["max_workers"])
    lc["paths"] = {"cache": cfg["paths"]["processed"] + "/label_cache", "read_cache": lc["paths"]["cache"]}

    current_dir = cfg.path_of("processed") / lc["l10_dir"]
    source = json.loads((current_dir / "run.json").read_text())
    if source["config_hash"] != cfg.hash:
        raise ValueError("Current L10 run belongs to another config")
    hashes = {name: sha256_file(current_dir / name) for name in ("free_units.parquet", "run.json")}
    prior_hashes = {name: sha256_file(old_dir / name) for name in (
        "suggestions.parquet", "calls.parquet", "references.parquet", "qa/reference.png", "run.json")}
    pages = set(cfg.pilot_folios)
    current = units.load_free_units(cfg, lc, lc["l10_dir"])
    if any(r["recover_config_hash"] != source["recover_config_hash"] or r["folio"] not in pages for r in current):
        raise ValueError("Free-unit rows differ from their L10 run")
    old = [r for r in units.load_free_units(baseline, lc, lc["l10_dir"]) if r["folio"] in pages]
    for folio in {r["folio"] for r in old}:
        if l0_sha(baseline)[s1_key(baseline, folio)] != l0_sha(cfg)[s1_key(cfg, folio)]:
            raise ValueError(f"{folio}: previous votes used another S1 scan")
    repeats = lc["model"]["repeats"]
    old_votes = _read_votes(old_dir, pages, prior, repeats)
    inherited, changed, retired = partition(current, old, old_votes)
    from_baseline = len(inherited)
    reviewed_evidence = {}
    protocol_hash = hash_config({"reference_sha256": prior_hashes["qa/reference.png"], "batch": lc["batch"],
                                 "model": lc["model"], "units": lc["units"], "prompt": lc["prompts"]["units"]})
    if unreviewed:
        if sha256_file(old_l10 / "attachments.parquet") != prior["l10_input_sha256"]["attachments.parquet"]:
            raise ValueError("Original attachment proposals changed since their L11 run")
        reused, changed, reviewed_evidence = _reviewed_matches(cfg, lc, changed, protocol_hash)
        inherited.update(reused)
        hashes["attachments.parquet"] = sha256_file(current_dir / "attachments.parquet")
        prior_hashes["attachment_checks.parquet"] = sha256_file(old_dir / "attachment_checks.parquet")
    inputs = {"labels": lc, "baseline_sha256": prior_hashes, "reviewed_sha256": reviewed_evidence}
    provenance = {"layer_version": lc["layer_version"], "config_hash": cfg.hash,
                  "labels_config_hash": hash_config(inputs), "recover_config_hash": source["recover_config_hash"]}
    checks = _attachment_checks(cfg, baseline, old_dir, provenance) if unreviewed else []
    refs = pq.read_table(old_dir / "references.parquet", columns=["label", "eva"]).to_pylist()
    classes = {r["label"]: r["eva"] for r in refs}
    fresh, calls, crops = judge_changed(cfg, lc, changed, old_dir / "qa/reference.png", classes,
                                       provenance, prior["model"], cache_only)
    expected = len(calls)
    suggestions = []
    for row in current:
        uid = row["unit_id"]
        if uid in inherited:
            suggestions.append({**inherited[uid], **provenance, "unit_id": uid})
        else:
            suggestions.append(fresh[uid])
    if any(sha256_file(current_dir / name) != checksum for name, checksum in hashes.items()):
        raise ValueError("Current L10 inputs changed during voting")
    for name, rows in (("suggestions", suggestions), ("calls", sorted(calls, key=lambda r: r["call_key"])),
                       ("attachment_checks", checks)):
        schema = load_schema(cfg.path_of("schemas") / f"l11_{name}.v1.json")[0]
        write_parquet(stored(rows), schema, output / f"{name}.parquet")

    changed_votes = [r for r in suggestions if r["unit_id"] not in inherited]
    qdir = output / "qa"
    qdir.mkdir(exist_ok=True)
    sample = qa._class_examples(changed_votes, lc["qa"]["examples_per_class"])
    qa._sheets(qdir, "changed", sample, lambda r: crops[r["unit_id"]], lc["qa"],
               lambda r: (f'{r["folio"]} · {r["verdict"]} · {qa._majority(r, repeats)}',
                          r["unit_id"]))

    # The source call keys and original panel slots are retained on each inherited row.
    summary = {**provenance, "model": prior["model"], "cache_only": cache_only, "l10_source": source,
               "l10_input_sha256": hashes, "baseline": str(baseline["paths"]["processed"]),
               "baseline_sha256": prior_hashes, "unit_protocol_hash": protocol_hash,
               "free": len(current), "inherited": len(inherited),
               "inherited_baseline": from_baseline, "inherited_reviewed": len(inherited) - from_baseline,
               "reviewed_sha256": reviewed_evidence, "attached_parts": len(checks),
               "changed": len(changed), "retired": len(retired), "calls": expected,
               "answered_calls": sum(c["error"] is None for c in calls),
               "complete_votes": sum(r["n_valid"] == repeats for r in suggestions),
               "new_free_unit_ids": [r["unit_id"] for r in changed],
               "before_counts": _counts(old_votes), "retired_counts": _counts(retired),
               "inherited_counts": _counts(inherited.values()),
               "changed_counts": _counts(changed_votes),
               "after_counts": _counts(suggestions)}
    meta = output / "run.json"
    tmp = meta.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    tmp.replace(meta)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--baseline", required=True, help="pipeline config of the reviewed L11 reference build")
    parser.add_argument("--cache-only", action="store_true", help="write a replay with unresolved changed masks")
    parser.add_argument("--unreviewed", action="store_true", help="label unreviewed L10 after the reviewed run")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(run(Config.load(args.config), Config.load(args.baseline), args.cache_only, args.unreviewed))
