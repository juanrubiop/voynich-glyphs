"""Publish a side build of the saved v3 word and free-unit cuts."""

import argparse
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import mkdtemp

import pyarrow.parquet as pq

from scripts.audit_cut_quality import pixel_partition
from voynich_glyphs.config import Config
from voynich_glyphs.glyphs import agreement
from voynich_glyphs.glyphs.faint_build import overlay_table, read_run, shared_frame_overlap, write_json
from voynich_glyphs.registration.model_tables import _link
from voynich_glyphs.sources.http import sha256_file


def changed_words(before, after):
    """Match positions by reader identity, including merged word positions on their owner boxes."""
    def indexed(rows):
        index = {(u["word_id"], u["method"], u["position"], u["reader_word_index"], u["label"]): u for u in rows}
        if len(index) != len(rows):
            raise ValueError("Duplicate glyph position in source or refined word")
        return index

    old, new = indexed(before), indexed(after)
    if old.keys() != new.keys():
        raise ValueError("Ring refit changed the identity of a reader position")
    touched = {key[:2] for key in old if old[key] != new[key]}
    before_parts, after_parts = defaultdict(list), defaultdict(list)
    for key in old:
        pair = key[:2]
        if pair in touched:
            before_parts[pair].append(old[key])
            after_parts[pair].append(new[key])
    for pair in touched:
        pixel_partition(before_parts[pair], after_parts[pair])
    return {wid for wid, _ in touched}


def publish_words(cfg, source, layer, stage, overlay, meta):
    from voynich_glyphs.glyphs.ring_quality import refine_page

    base = source.path_of("processed")
    run = read_run(base / layer)
    gc = cfg["glyphs"]
    widths = read_run(base / "l5")["final_relative_widths"]
    is_l5 = layer == "l5"
    ag_layer, ag_table = ("l6", "words") if is_l5 else (layer, "agreement")
    updates = defaultdict(list)
    touched = set()
    changed = Counter()
    for folio in cfg["cut_quality"]["rings"]["folios"]:
        page = [("folio", "=", folio)]
        original, statuses = (pq.read_table(base / layer / f"{name}.parquet", filters=page).to_pylist()
                              for name in ("units", "words"))
        units, words = refine_page(cfg, source, folio, [u.copy() for u in original],
                                   [w.copy() for w in statuses], widths)
        affected = changed_words(original, units)
        if not affected:
            continue
        selected = [u for u in units if u["word_id"] in affected]
        word_rows = [w for w in words if w["word_id"] in affected]
        changed[folio] = len(affected)
        faint_pairs = {(w["word_id"], w["method"]) for w in word_rows if w["status"].startswith("aligned_faint_")}
        faint_ids = {u["unit_id"] for u in selected if (u["word_id"], u["method"]) in faint_pairs}
        pos, agree = agreement.compare(selected, gc["readers"], gc["qa"]["baseline_method"],
                                       gc["qa"]["iou_threshold"], cfg.layer_version("l6"), cfg.hash,
                                       overlap=shared_frame_overlap(faint_ids))
        if not is_l5:
            for r in pos + agree:
                r.update(layer_version=run["layer_version"], recover_config_hash=run["recover_config_hash"])
        touched.update(affected)
        for name, rows in ((f"{layer}/units", selected), (f"{layer}/words", word_rows),
                           (f"{ag_layer}/positions", pos), (f"{ag_layer}/{ag_table}", agree)):
            updates[name].extend(dict(r, config_hash=meta["config_hash"]) for r in rows)

    for name in (f"{layer}/units", f"{layer}/words", f"{ag_layer}/positions", f"{ag_layer}/{ag_table}"):
        overlay(f"{name}.parquet", additions=updates[name], remove_words=touched)
    extra = {**meta, "refined_boxes": dict(changed)}
    if is_l5:
        write_json(stage / "l6/run.json", {**read_run(base / "l6"), **extra})
    else:
        from voynich_glyphs.recover.free_quality import rebuild_free_table
        for path in (base / layer).glob("*.parquet"):
            if path.stem not in ("units", "words", "positions", "agreement", "free_units"):
                overlay(path.relative_to(base))
        rel = Path(layer) / "free_units.parquet"
        rebuild_free_table(cfg, base / rel, stage / rel, source_cfg=source)
        if review := run.get("attachment_review"):
            # The vote table and all its original call keys are part of the frozen v3 snapshot.
            extra["attachment_review_source"] = str((base / review["table"]).relative_to(cfg.root))
    write_json(stage / layer / "run.json", {**run, **extra})
    print(f"{layer}: refined {len(touched)} word boxes", flush=True)


def activate(out, stage):
    """Expose the completed tables through one pointer, including on a second build."""
    current = out / ".cut-current"
    previous = current.resolve() if current.is_symlink() else None
    if previous is not None and (previous.parent != out.resolve() or not previous.name.startswith(".cut-tables-")):
        raise ValueError(f"{current} points outside the cut-quality generations")
    # On a first run, activate the complete generation before creating the stable filenames.
    # On subsequent runs they continue to resolve to the previous generation until the switch.
    if previous is None:
        _link(current, Path(stage.name))
    for file in stage.rglob("*"):
        if file.is_file():
            rel = file.relative_to(stage)
            dest = out / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            _link(dest, Path(os.path.relpath(current / rel, dest.parent)))
    _link(current, Path(stage.name))
    if previous is not None and previous != stage.resolve():
        shutil.rmtree(previous)


def build(cfg):
    opts = cfg["cut_quality"]
    source = Config.load(cfg.root / opts["source_config"])
    base, out = source.path_of("processed"), cfg.path_of("processed")
    if base.resolve().is_relative_to(out.resolve()) or out.resolve().is_relative_to(base.resolve()):
        raise ValueError("Quality and source directories must be disjoint")
    if source.hash != opts["input_hash"]:
        raise ValueError("The requested source config differs from the v3 snapshot")
    for rel, expected in opts["source_sha256"].items():
        if sha256_file(base / rel) != expected:
            raise ValueError(f"{rel}: source SHA-256 differs from the saved snapshot")
    out.mkdir(parents=True, exist_ok=True)
    meta = dict(config_hash=cfg.hash, source_config_hash=source.hash, source_build=str(base.relative_to(cfg.root)))
    stage = Path(mkdtemp(prefix=".cut-tables-", dir=out))
    try:
        def overlay(rel, **kwargs):
            overlay_table(base / rel, stage / rel, cfg.hash, source.hash, folios=None, **kwargs)

        # The downstream word coverage inventory reads L1 and L2 with the side build's hash.
        for layer in ("l1", "l2"):
            for p in (base / layer).glob("*.parquet"):
                overlay(p.relative_to(base))
            write_json(stage / layer / "run.json", {**read_run(base / layer), **meta})
        for p in (base / "l5/faint").glob("*.parquet"):
            overlay(p.relative_to(base))
        decisions = json.loads((base / "l5/faint/decisions.json").read_text())
        write_json(stage / "l5/faint/decisions.json", {**decisions, **meta, "decisions":
                   [dict(r, config_hash=cfg.hash) for r in decisions["decisions"]]})
        for layer in ("l5", "l10", "l10_reviewed"):
            publish_words(cfg, source, layer, stage, overlay, meta)
        activate(out, stage)
    finally:
        if (out / ".cut-current").resolve() != stage.resolve():
            shutil.rmtree(stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    build(Config.load(parser.parse_args().config))
