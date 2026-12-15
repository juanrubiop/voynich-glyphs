"""Build the scoped L5/L10 side tables from the saved manuscript snapshot."""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.glyphs import agreement
from voynich_glyphs.glyphs.faint_inventory import inventory
from voynich_glyphs.glyphs.segment import Model
from voynich_glyphs.recover import run as recover
from voynich_glyphs.recover.attach import union_region
from voynich_glyphs.schema import TableWriter, load_schema, to_table, write_parquet
from voynich_glyphs.sources.http import sha256_file
from voynich_glyphs.strokes.run import page_bands
from voynich_glyphs.wordink import grow_kernel, own_region


def read_run(directory):
    return json.loads((directory / "run.json").read_text())


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def remaining(cfg, source):
    """Intersect the L5 inventory with actual missing reader identities after recover."""
    boxes, rows = inventory(source, cfg["faint"])
    by_page = defaultdict(set)
    loci = {}
    for row in rows:
        if row["still_missing"]:
            rd = row["reader"]
            key = (rd, row["locus_id"], row["word_index"])
            for wid in row["box_ids"].split():
                by_page[boxes[wid]["folio"]].add(key)
                loci[wid, rd] = row["locus_id"], tuple(boxes[wid][rd.lower() + "_word_indices"])
    return by_page, loci


def overlay_table(src, dst, chash, source_hash, folios, additions=(), *, remove_words=(), replace_pairs=()):
    """Stream inherited rows in their original order, retaining every field except build provenance."""
    pf = pq.ParquetFile(src)
    schema = pf.schema_arrow
    with TableWriter(dst, schema) as writer:
        for batch in pf.iter_batches():
            table = pa.Table.from_batches([batch])
            if table["config_hash"].unique().to_pylist() != [source_hash]:
                raise ValueError(f"{src} has unexpected provenance")
            if folios is not None:
                table = table.filter(pc.is_in(table["folio"], value_set=pa.array(folios)))
            if remove_words:
                table = table.filter(pc.invert(pc.is_in(table["word_id"], value_set=pa.array(sorted(remove_words)))))
            if replace_pairs:
                keep = []
                for wid, method, count in zip(*(table[c].to_pylist() for c in ("word_id", "method", "n_units"))):
                    match = (wid, method) in replace_pairs
                    if match and count:
                        raise ValueError(f"attempt to replace a successful alignment: {wid} {method}")
                    keep.append(not match)
                table = table.filter(pa.array(keep, type=pa.bool_()))
            table = table.set_column(schema.get_field_index("config_hash"), schema.field("config_hash"),
                                     pa.repeat(chash, len(table)))
            writer.write(table)
        if additions:
            writer.write(to_table(list(additions), schema))


def recovered_masks(source, rc, word_rows):
    """Reconstruct only the L9 additions needed for the rescued units' recovered_px fields."""
    base = source.path_of("processed")
    touched = {r["word_id"] for r in word_rows}
    if not touched:
        return {}
    attached = {r["cand_id"]: touched.intersection(r["word_ids"])
                for r in pq.read_table(base / "l10/attachments.parquet",
                                       columns=["cand_id", "word_ids"]).to_pylist()}
    candidates = {cid for cid, wids in attached.items() if wids}
    if not candidates:
        return {}
    recipients = set().union(*(attached[cid] for cid in candidates))
    l10_words = pq.read_table(base / "l10/words.parquet", columns=["word_id", "recovered_px"],
                              filters=[("word_id", "in", sorted(recipients))]).to_pylist()
    counts = {r["word_id"]: r["recovered_px"] for r in l10_words}
    pieces = [p for p in recover.load_pieces(source, rc, base / "l9") if p.cand_id in candidates]
    parts, _ = recover.attach_all(source, rc, pieces)
    kernel = grow_kernel(source["strokes"]["word_polygon_grow_px"])
    masks = {}
    for f in {r["folio"] for r in word_rows if r["word_id"] in recipients}:
        ws = pq.read_table(source.path_of("words") / "words.parquet", filters=[("folio", "=", f)]).to_pylist()
        ms = pq.read_table(source.path_of("ink") / "masks.parquet",
                           filters=[("folio", "=", f), ("source", "=", source["glyphs"]["source"])]).to_pylist()
        bands = page_bands(source, f, ws, ms)
        mask_by_word = {r["word_id"]: r for r in ms if r["threshold"] == source["glyphs"]["threshold"]}
        for w in ws:
            wid = w["word_id"]
            if wid not in recipients:
                continue
            row = mask_by_word[wid]
            x, y, width, height = (row[k] for k in ("x0", "y0", "w", "h"))
            old = rle.decode(row["rle"], (height, width)) & own_region(w, x, y, width, height, kernel)
            if wid in bands:
                old &= bands[wid].keep_components(old, x, y)
            x, y, _, added = union_region(x, y, old, parts[wid])
            if wid in counts and int(added.sum()) != counts[wid]:
                raise ValueError(f"{wid}: reconstructed L9 additions differ from the saved L10 word")
            masks[wid] = (x, y, added)
    return masks


def overlap(unit, recovered):
    if recovered is None:
        return 0
    x0, y0, mask = recovered
    ys, xs = np.nonzero(rle.decode(unit["rle"], (unit["region_h"], unit["region_w"])))
    xs, ys = xs + unit["region_x0"] - x0, ys + unit["region_y0"] - y0
    inside = (xs >= 0) & (ys >= 0) & (xs < mask.shape[1]) & (ys < mask.shape[0])
    return int(mask[ys[inside], xs[inside]].sum())


def shared_frame_overlap(new_ids):
    """Compare new masks on A's S1 tangent; retain the saved metric between inherited units."""
    spans = {}

    def project(unit, dx, dy):
        key = unit["unit_id"], dx, dy
        if key not in spans:
            ys, xs = np.nonzero(rle.decode(unit["rle"], (unit["region_h"], unit["region_w"])))
            if len(xs):
                along = (xs + unit["region_x0"]) * dx + (ys + unit["region_y0"]) * dy
                spans[key] = float(along.min()), float(along.max()) + 1
            else:
                spans[key] = (0., 0.)
        return spans[key]

    def compare(a, b):
        if a["unit_id"] not in new_ids and b["unit_id"] not in new_ids:
            return agreement.span_iou(a, b)
        dx, dy = a["axis_dx"], a["axis_dy"]
        a0, a1 = project(a, dx, dy)
        b0, b1 = project(b, dx, dy)
        intersection = max(0., min(a1, b1) - max(a0, b0))
        length = max(a1, b1) - min(a0, b0)
        return intersection / length if length else 0.

    return compare


def publish_layer(cfg, source, out, folios, layer, units, words, rc, metadata):
    """Update agreement only on boxes receiving a new reader hypothesis; keep every other tuple."""
    base = source.path_of("processed")
    original, dest = base / layer, out / layer
    run = read_run(original)
    src_hash, chash = cfg["faint"]["source_hash"], cfg.hash
    kwargs = dict(chash=chash, source_hash=src_hash, folios=folios)
    touched = {r["word_id"] for r in words}
    if layer == "l10":
        rh = recover.recover_hash(rc)
        if rh != run["recover_config_hash"]:
            raise ValueError("recover config differs from the saved L10")
        prov = {"layer_version": run["layer_version"], "recover_config_hash": rh}
        masks = recovered_masks(source, rc, words)
        units = [dict(u, **prov, recovered_px=overlap(u, masks.get(u["word_id"]))) for u in units]
        words = [dict(w, **prov, recovered_px=int(masks[w["word_id"]][2].sum()) if w["word_id"] in masks else 0)
                 for w in words]
    overlay_table(original / "units.parquet", dest / "units.parquet", additions=units, **kwargs)
    overlay_table(original / "words.parquet", dest / "words.parquet", additions=words,
                  replace_pairs={(w["word_id"], w["method"]) for w in words}, **kwargs)
    cols = ["word_id", "folio", "method", "position", "label", "axis_min", "axis_max", "axis_dx", "axis_dy",
            "x_min", "x_max", "family", "member", "unit_id", "rle",
            "region_x0", "region_y0", "region_w", "region_h"]
    existing = pq.read_table(original / "units.parquet", columns=cols,
                             filters=[("word_id", "in", sorted(touched))]).to_pylist() if touched else []
    g = cfg["glyphs"]
    pos, agree = agreement.compare(existing + units, g["readers"], g["qa"]["baseline_method"],
                                   g["qa"]["iou_threshold"], cfg.layer_version("l6"), chash,
                                   overlap=shared_frame_overlap({u["unit_id"] for u in units}))
    if layer == "l10":
        for row in pos + agree:
            row.update(prov)
        for name in ("free_units.parquet", "attachments.parquet"):
            overlay_table(original / name, dest / name, **kwargs)
        agdir, target, name = original, dest, "agreement.parquet"
    else:
        agdir, target, name = base / "l6", out / "l6", "words.parquet"
    overlay_table(agdir / name, target / name, additions=agree, remove_words=touched, **kwargs)
    overlay_table(agdir / "positions.parquet", target / "positions.parquet", additions=pos,
                  remove_words=touched, **kwargs)
    write_json(dest / "run.json", {**run, **metadata, "config_hash": chash})
    if layer == "l5":
        write_json(target / "run.json", {**read_run(agdir), **metadata, "config_hash": chash})


def build(cfg, folios=None):
    from voynich_glyphs.glyphs.faint import rescue_page
    from voynich_glyphs.glyphs.faint_filter import apply_cut_review

    p = cfg["faint"]
    source = Config.load(cfg.root / p["source_config"])
    base = source.path_of("processed")
    out = cfg.path_of("processed")
    if base.resolve() == out.resolve() or base.resolve() in out.resolve().parents:
        raise ValueError("side output must be separate from the source build")
    if folios:
        unknown = set(folios) - set(cfg.pilot_folios)
        if unknown:
            raise ValueError(f"unknown page keys: {sorted(unknown)}")
        folios = sorted(set(folios))
        out = out / "subsets" / "_".join(folios)
    rc = Config.load(cfg.root / p["recover_config"]).data
    prior = read_run(base / "l5")
    for d in ("l2", "l3", "l4", "l5", "l6", "l10"):
        if read_run(base / d)["config_hash"] != p["source_hash"]:
            raise ValueError(f"{d} source config differs from recorded snapshot")
    for rel, expected in p["source_sha256"].items():
        if sha256_file(base / rel) != expected:
            raise ValueError(f"{rel}: source file differs from the saved snapshot")
    by_page, loci = remaining(cfg, source)
    trans = {(r["reader"], r["locus_id"], r["word_index"]): r for r in pq.read_table(
        source.path_of("transcriptions") / "words.parquet",
        columns=["reader", "locus_id", "word_index", "sta_glyphs", "eva_first"]).to_pylist()}
    g = cfg["glyphs"]
    model = Model(prior["final_relative_widths"], g["width_sigma"], g["cut_weight"], g["link_weight"], 0., {})
    units, words, audit, extra_edges = [], [], [], []
    rescued = set()
    pages = folios or cfg.pilot_folios
    for f in pages:
        todo = by_page[f] - rescued
        if not todo:
            continue
        us, ws, rows = rescue_page(cfg, source, f, todo, trans, model, extra_edges=extra_edges)
        keys = {(u["method"], loci[u["word_id"], u["method"]][0], u["reader_word_index"]) for u in us}
        if not keys <= todo:
            raise ValueError(f"{f}: proposed units outside the missing reader identities")
        logging.info("%s: added %d reader units for %d/%d missing reader words", f, len(us), len(keys), len(todo))
        rescued.update(keys)
        units.extend(us)
        words.extend(ws)
        audit.extend(rows)
    automatic_units, automatic_words, automatic_audit = units, words, audit
    units, words, audit, rejected = apply_cut_review(cfg, units, words, audit, loci)
    accepted = {(u["method"], loci[u["word_id"], u["method"]][0], u["reader_word_index"]) for u in units}
    provenance = {"source_build": str(base.relative_to(cfg.root)), "source_config_hash": p["source_hash"],
                  "source_sha256": p["source_sha256"],
                  "pages": pages, "eligible_reader_words": len(set().union(*(by_page[f] for f in pages))),
                  "automatic_reader_words": len(rescued), "automatic_units": len(automatic_units),
                  "review_rejected_units": len(rejected),
                  "rescued_reader_words": len(accepted), "added_reader_units": len(units)}
    edges = {row["edge_id"]: row for row in extra_edges}
    edge_path = "l4_registered/edges.parquet"
    provenance["registered_box_edges"] = edge_path
    chash = cfg.hash
    out.mkdir(parents=True, exist_ok=True)
    # Construct and validate the whole set before publishing any result. The decision
    # manifest is replaced last, after all paths referenced by this generation exist.
    with TemporaryDirectory(prefix=".build-", dir=out) as temp:
        stage = Path(temp)
        for name, additions in (("units", automatic_units), ("words", automatic_words)):
            schema = load_schema(cfg.path_of("schemas") / f"l5_{name}.v1.json")[0]
            write_parquet(additions, schema, stage / "automatic" / f"{name}.parquet", group_by="folio")
        write_json(stage / "automatic/decisions.json", {"config_hash": chash, "decisions":
                   [dict(row, config_hash=chash) for row in automatic_audit]})
        write_parquet(list(edges.values()), load_schema(cfg.path_of("schemas") / "faint_box_edges.v1.json")[0],
                      stage / edge_path, group_by="folio")
        for layer in ("l5", "l10"):
            logging.info("Publishing complete %s tables", layer)
            publish_layer(cfg, source, stage, folios, layer, units, words, rc, provenance)
        for file in sorted(stage.glob("*/*")):
            dest = out / file.relative_to(stage)
            dest.parent.mkdir(parents=True, exist_ok=True)
            file.replace(dest)
        write_json(out / "decisions.json", {"config_hash": chash, **provenance,
                   "decisions": [dict(row, config_hash=chash) for row in audit]})
    print(f"{len(pages)} pages, {len(accepted)} reader words gained {len(units)} glyph units in {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--folios", nargs="+", help="build selected pages in the side output's subsets directory")
    args = parser.parse_args()
    build(Config.load(args.config), args.folios)


if __name__ == "__main__":
    main()
