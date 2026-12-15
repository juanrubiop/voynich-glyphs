"""Combine the pinned reader additions and cut refits into one manuscript geometry generation."""

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import mkdtemp

import pyarrow.parquet as pq

from scripts.build_cut_quality import activate
from scripts.compare_last_words import STAGES, read_csv
from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.glyphs import agreement
from voynich_glyphs.glyphs.faint_build import overlay_table, overlap, read_run, shared_frame_overlap, write_json
from voynich_glyphs.recover.free_quality import page_widths, refine_candidate
from voynich_glyphs.schema import write_parquet
from voynich_glyphs.sources.http import sha256_file
from voynich_glyphs.words.build import PAGE_META, word_id


def last_placements(cfg, quality, last):
    """Materialize reviewed native rectangles and their explicit reader links in the L1/L2 schemas."""
    last_root = last.path_of("processed")
    entries = read_csv(last_root / "placement/placements.csv")
    groups = defaultdict(list)
    for r in entries:
        groups[r["word_id"]].append(r)
    folios = sorted({r["folio"] for r in entries})
    loci = sorted({r["locus_id"] for r in entries})
    filt = [("folio", "in", folios)]
    l1 = quality.path_of("registration")
    parents = {r["folio"]: r for r in pq.read_table(l1 / "box_pages.parquet", filters=filt).to_pylist()}
    original = pq.read_table(l1 / "boxes.parquet", filters=filt,
                             columns=["folio", "box_index", "source_reader", "source_word_index",
                                      "it_word_index"]).to_pylist()
    bridge = cfg["registration"]["boxes"]["bridge_reader"]
    next_index = Counter()
    order = {}
    for b in original:
        f, i = b["folio"], b["box_index"]
        next_index[f] = max(next_index[f], i + 1)
        order[f, i] = (b["source_reader"] or bridge,
                       b["source_word_index"] if b["source_reader"] else b["it_word_index"])
    trans = cfg.path_of("transcriptions")
    targets = {(r["reader"], r["locus_id"], r["word_index"]): r
               for r in pq.read_table(trans / "words.parquet", filters=[("locus_id", "in", loci)]).to_pylist()}
    lines = {(r["reader"], r["locus_id"]): r
             for r in pq.read_table(trans / "lines.parquet", filters=[("locus_id", "in", loci)]).to_pylist()}
    thresholds = {p["folio"]: p["ink_threshold"] for p in read_run(quality.path_of("words"))["pages"]}
    chash, lhash = cfg.hash, last.hash
    rectangles, words = [], []
    for wid, links in groups.items():
        first = links[0]
        if any(any(r[k] != first[k] for k in ("folio", "locus_id", "x0", "y0", "x1", "y1",
                                              "source_reader", "source_word_index")) for r in links):
            raise ValueError(f"{wid}: inconsistent reviewed placements")
        f, lid, src = first["folio"], first["locus_id"], first["source_reader"]
        ix = int(first["source_word_index"])
        src_word = targets[src, lid, ix]
        x, y, x1, y1 = [int(first[k]) for k in ("x0", "y0", "x1", "y1")]
        w, h = x1 - x, y1 - y
        page = parents[f]
        if (word_id(f, (x, y, w, h), "last_word_placement") != wid
                or not (0 <= x < x1 <= page["s1_width"] and 0 <= y < y1 <= page["s1_height"])):
            raise ValueError(f"{wid}: invalid placement geometry or physical S1 frame")
        i = next_index[f]
        next_index[f] += 1
        order[f, i] = (src, ix)
        common = dict(folio=f, line_id=lid, box_index=i, box_source="last_word_placement",
                      box_text=src_word["eva_first"], config_hash=chash, x=x, y=y, w=w, h=h,
                      it_locus_id=lid if src == bridge else None, it_word_index=ix if src == bridge else None)
        rectangles.append(dict(common, source_reader=src, source_word_index=ix,
                               frame_x=x, frame_y=y, frame_w=w, frame_h=h, line_dx=0., line_dy=0.,
                               word_dx=0., word_dy=0., word_score=None, word_accepted=True, votes=None,
                               consensus_iou=None, coverage_global=None, coverage_line=None, coverage_word=None,
                               layer_version=cfg.layer_version("l1"), s1_image_id=page["s1_image_id"],
                               transcription_folio=page["transcription_folio"], source_config_hash=lhash))
        meta = lines.get((cfg["words"]["metadata_reader"], lid)) or lines[src, lid]
        # These are reviewed rectangles. No L2 component snap was performed or assigned to them.
        row = dict(common, word_id=wid, order_in_line=ix, box_x=x, box_y=y, box_w=w, box_h=h,
                   polygon_x=[x, x1, x1, x], polygon_y=[y, y, y1, y1], snapped=False,
                   n_components=0, ink_px=0, ink_threshold=thresholds[f], it_word=common["box_text"]
                   if src == bridge else None, layer_version=cfg.layer_version("l2"),
                   **{k: meta[k] for k in ("locus_type", *PAGE_META)})
        for rd in cfg["glyphs"]["readers"]:
            indices = sorted(int(r["word_index"]) for r in links if r["reader"] == rd)
            if len(set(indices)) != len(indices):
                raise ValueError(f"{wid} {rd}: duplicate reader link")
            tokens = [targets[rd, lid, j] for j in indices]
            rd_fields = dict(locus_id=lid if (rd, lid) in lines else None, word_indices=indices,
                             words=[t["eva_first"] for t in tokens], native=[t["native"] for t in tokens],
                             alignment=("split" if len(indices) > 1 else "1:1") if indices else "unmatched",
                             cost=None, sep_after=tokens[-1]["sep_after"] if tokens else None)
            row.update({rd.lower() + "_" + k: v for k, v in rd_fields.items()})
        words.append(row)

    lines_out, pages_out = [], []
    for f in folios:
        boxes = [b for b in rectangles if b["folio"] == f]
        parent = parents[f]
        common = {k: boxes[0][k] for k in ("folio", "box_source", "config_hash", "layer_version",
                                              "s1_image_id", "transcription_folio", "source_config_hash")}
        counts = Counter(b["line_id"] for b in boxes)
        for lid, n in counts.items():
            lines_out.append(dict(common, line_id=lid, n_boxes=n, dx=0., dy=0., field_dx=0., field_dy=0.,
                                  score=None, accepted=False))
        pages_out.append(dict(common, frame_w=parent["s1_width"], frame_h=parent["s1_height"],
                              s1_width=parent["s1_width"], s1_height=parent["s1_height"], n_boxes=len(boxes),
                              n_linked=sum(b["it_word_index"] is not None for b in boxes), n_lines=len(counts),
                              scale=1., tx=0., ty=0., box_key=None, model=None, n_targets=None, global_score=None,
                              coverage_global_median=None, coverage_line_median=None, coverage_word_median=None))

    existing = pq.read_table(quality.path_of("words") / "words.parquet",
                             filters=[*filt, ("line_id", "in", loci)]).to_pylist()
    if set(groups).intersection(r["word_id"] for r in existing):
        raise ValueError("A supplemental placement reuses a registered word ID")
    # Use the same source-index order as L2 build_page, including mixed-reader lines.
    by_line = defaultdict(list)
    for row in words:
        by_line[row["folio"], row["line_id"]].append(row)
    for row in existing:
        if (key := (row["folio"], row["line_id"])) in by_line:
            by_line[key].append(row)
    modified = set()
    for (f, _), rs in by_line.items():
        def source_order(row):
            _, index = order[f, row["box_index"]]
            return index is None, index, row["box_x"]

        rs.sort(key=source_order)
        if len({order[f, r["box_index"]][0] for r in rs}) > 1:
            for rd in cfg["glyphs"]["readers"]:
                field = rd.lower() + "_word_indices"
                if all(r[field] for r in rs):
                    rs.sort(key=lambda r: r[field][0])
                    break
        for n, r in enumerate(rs):
            if r["word_id"] not in groups and r["order_in_line"] != n:
                modified.add(r["word_id"])
                words.append(r)
            r.update(order_in_line=n, config_hash=chash)
    return {"boxes": rectangles, "box_lines": lines_out, "box_pages": pages_out}, words, modified


def attachment_masks(directory, layer, units):
    """Unreviewed proposals and reviewed recipients can differ on the same word."""
    touched = {r["word_id"] for r in units}
    masks = defaultdict(list)
    if layer == "l5":
        return masks
    field = "word_id" if layer == "l10" else "recipient"
    routes = directory / "l10_reviewed/attachment_routes.parquet"
    for r in pq.read_table(routes, filters=[(field, "in", sorted(touched))]).to_pylist():
        masks[r[field]].append((r["region_x0"], r["region_y0"],
                                rle.decode(r["rle"], (r["region_h"], r["region_w"]))))
    return masks


def word_tables(cfg, quality, layer, new_units, owners, sequences, overlay):
    root = quality.path_of("processed")
    run = read_run(root / layer)
    touched = {u["word_id"] for u in new_units}
    subset = [("word_id", "in", sorted(touched))]
    existing = pq.read_table(root / layer / "units.parquet", filters=subset).to_pylist()
    status = {(r["word_id"], r["method"]): r for r in
              pq.read_table(root / layer / "words.parquet", filters=subset).to_pylist()}
    keys = {(u["word_id"], u["method"]) for u in new_units}
    if keys.intersection((u["word_id"], u["method"]) for u in existing):
        raise ValueError(f"{layer}: adding a last-word partition would overwrite an existing reader")
    is_l5 = layer == "l5"
    chash = cfg.hash
    prov = dict(layer_version=run["layer_version"], config_hash=chash)
    if not is_l5:
        prov["recover_config_hash"] = run["recover_config_hash"]
    unit_cols = pq.read_schema(root / layer / "units.parquet").names
    masks = attachment_masks(root, layer, new_units)
    additions, by_pair = [], defaultdict(list)
    for u in new_units:
        wid, rd, idx = u["word_id"], u["method"], u["reader_word_index"]
        w = owners[wid]
        if (w["folio"] != u["folio"] or w[rd.lower() + "_locus_id"] != u["locus_id"]
                or idx not in w[rd.lower() + "_word_indices"]):
            raise ValueError(f"{wid} {rd} {idx}: unit not linked to its final L2 word")
        if any(overlap(u, m) for m in masks[wid]):
            raise ValueError(f"{layer} {u['unit_id']}: supplemental S1 mask overlaps routed L9 ink")
        r = {k: u[k] for k in unit_cols if k in u} | prov
        if not is_l5:
            r["recovered_px"] = 0
        additions.append(r)
        by_pair[wid, rd].append(u)
    words = []
    for (wid, rd), us in sorted(by_pair.items()):
        u = us[0]
        complete = all(sequences[rd, p["locus_id"], p["reader_word_index"]] == "complete" for p in us)
        costs = [p["cost"] for p in us]
        row = dict(word_id=wid, folio=u["folio"], method=rd, source=u["source"], threshold=u["threshold"],
                   status="aligned_last_word" if complete else "partial_last_word", n_units=len(us),
                   n_edges=len({eid for p in us for eid in p["edge_ids"]}),
                   total_cost=sum(costs) if all(c is not None for c in costs) else None,
                   alignment_kind=owners[wid][rd.lower() + "_alignment"], **prov)
        if not is_l5:
            row["recovered_px"] = status.get((wid, rd), {}).get("recovered_px", 0)
        words.append(row)
    overlay(f"{layer}/units.parquet", additions=additions)
    overlay(f"{layer}/words.parquet", additions=words, replace_pairs=keys)
    g = cfg["glyphs"]
    new_ids = {u["unit_id"] for u in additions}
    if len(new_ids) != len(additions):
        raise ValueError("Duplicate supplemental unit IDs")
    pos, agree = agreement.compare(existing + additions, g["readers"], g["qa"]["baseline_method"],
                                   g["qa"]["iou_threshold"], cfg.layer_version("l6"), chash,
                                   overlap=shared_frame_overlap(new_ids))
    agreement_layer, summary = ("l6", "words") if is_l5 else (layer, "agreement")
    if not is_l5:
        for r in pos + agree:
            r.update(prov)
    overlay(f"{agreement_layer}/positions.parquet", additions=pos, remove_words=touched)
    overlay(f"{agreement_layer}/{summary}.parquet", additions=agree, remove_words=touched)


def free_table(cfg, v3, quality, stage, layer, changed_widths):
    """Reuse the completed refinements except on pages whose RF glyph-width estimate moved."""
    filename = Path(layer) / "free_units.parquet"
    quality_table = pq.read_table(quality.path_of("processed") / filename)
    current = quality_table.to_pylist()
    qhash = quality.hash
    if any(r["config_hash"] != qhash for r in current):
        raise ValueError(f"{filename}: stale quality rows")
    replacements = {}
    if changed_widths:
        filters = [("folio", "in", sorted(changed_widths)), ("method", "=", "cc_projection")]
        originals = pq.read_table(v3.path_of("processed") / filename, filters=filters).to_pylist()
        groups = defaultdict(list)
        for r in originals:
            groups[r["folio"], r["cand_id"]].append(r)
        active = {(r["folio"], r["cand_id"]) for r in current
                  if r["method"] == "cc_projection" and r["folio"] in changed_widths}
        if groups.keys() != active:
            raise ValueError(f"{layer}: v3 and quality free candidates differ")
        for (f, cid), rows in groups.items():
            advance = changed_widths[f]["after"]
            replacements[f, cid] = refine_candidate(rows, advance, cfg["recover"]["free_segmentation"]) if advance else rows
    out = []
    for r in current:
        key = r["folio"], r["cand_id"]
        if r["method"] == "cc_projection" and r["folio"] in changed_widths:
            out.extend(replacements.pop(key, ()))
        else:
            out.append(r)
    if replacements:
        raise ValueError(f"{layer}: quality snapshot is missing a v3 free candidate")
    chash = cfg.hash
    old_ids = {r["unit_id"] for r in current}
    new_ids = {r["unit_id"] for r in out}
    for r in out:
        r["config_hash"] = chash
    write_parquet(out, quality_table.schema, stage / filename)
    return dict(new_vs_quality=sorted(new_ids - old_ids), retired_vs_quality=sorted(old_ids - new_ids))


def build(cfg):
    sources = {k: Config.load(cfg.root / path, root=cfg.root) for k, path in cfg["composition"]["sources"].items()}
    v3, last, quality = (sources[k] for k in ("v3", "last", "quality"))
    qroot, lroot = quality.path_of("processed"), last.path_of("processed")
    out = cfg.path_of("processed")
    if any(out.resolve().is_relative_to(c.path_of("processed").resolve()) or
           c.path_of("processed").resolve().is_relative_to(out.resolve()) for c in sources.values()):
        raise ValueError("The composition needs a separate output directory")
    last_run = read_run(lroot)
    if (last_run["config_hash"] != last.hash or last_run["baseline_config_hash"] != v3.hash
            or read_run(qroot / "l5")["source_config_hash"] != v3.hash
            or cfg["recover"]["free_segmentation"] != quality["recover"]["free_segmentation"]
            or cfg["cut_quality"]["rings"] != quality["cut_quality"]["rings"]):
        raise ValueError("The side inputs or quality policy differ from the pinned generations")
    out.mkdir(parents=True, exist_ok=True)
    stage = Path(mkdtemp(prefix=".cut-tables-", dir=out))
    chash = cfg.hash
    qhash, lhash = quality.hash, last.hash
    try:
        def overlay(rel, **kwargs):
            overlay_table(qroot / rel, stage / rel, chash, qhash, folios=None, **kwargs)

        placements, placed_words, reordered = last_placements(cfg, quality, last)
        for name, additions in placements.items():
            overlay(f"l1/{name}.parquet", additions=additions)
        for path in sorted((qroot / "l1").glob("s2_*.parquet")):
            overlay(path.relative_to(qroot))
        overlay("l2/words.parquet", additions=placed_words, remove_words=reordered)

        new_units = []
        evidence = ["run.json", "placement/placements.csv", "comparison_l10/gained_words.csv",
                    "comparison_l10/missing_words.csv"]
        for name in STAGES:
            evidence.extend([f"{name}/units.parquet", f"{name}/edges.parquet"])
            new_units.extend(pq.read_table(lroot / name / "units.parquet").to_pylist())
        for rel in evidence:
            target = stage / "last_words" / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(lroot / rel, target)
        if (len(new_units) != last_run["added_units"] or
                any(u["method"] not in cfg["glyphs"]["readers"] or u["config_hash"] != lhash for u in new_units)):
            raise ValueError("Last-word additions differ from the reviewed reader-unit inventory")
        # No new last-word cut is on a configured ring page. Both linear refits can therefore be reused.
        if set(u["folio"] for u in new_units).intersection(cfg["cut_quality"]["rings"]["folios"]):
            raise ValueError("Last-word changes on a refit folio need a joint ring review")
        owners = {r["word_id"]: r for r in pq.read_table(stage / "l2/words.parquet",
                  filters=[("word_id", "in", sorted({u["word_id"] for u in new_units}))]).to_pylist()}
        sequences = {(r["reader"], r["locus_id"], int(r["word_index"])): r["sequence"]
                     for r in read_csv(lroot / "comparison_l10/gained_words.csv")}
        for path in sorted((qroot / "l5/faint").glob("*.parquet")):
            overlay(path.relative_to(qroot))
        faint = json.loads((qroot / "l5/faint/decisions.json").read_text())
        write_json(stage / "l5/faint/decisions.json", {**faint, "config_hash": chash, "decisions":
                   [dict(r, config_hash=chash) for r in faint["decisions"]]})
        policy = cfg["recover"]["free_segmentation"]
        old_widths = page_widths(v3, policy)
        new_widths = page_widths(cfg, policy, words_path=stage / "l2/words.parquet")
        widths = {f: {"before": old_widths.get(f), "after": new_widths.get(f)}
                  for f in sorted(old_widths.keys() | new_widths.keys()) if old_widths.get(f) != new_widths.get(f)}
        meta = dict(v3_config_hash=v3.hash, quality_config_hash=qhash, last_words_config_hash=last.hash,
                    supplemental_reader_units=len(new_units), supplemental_boxes=len(placements["boxes"]),
                    supplemental_reader_words=len(sequences), changed_free_glyph_widths=widths)
        changed_free = {}
        for layer in ("l5", "l10", "l10_reviewed"):
            word_tables(cfg, quality, layer, new_units, owners, sequences, overlay)
            if layer != "l5":
                for path in sorted((qroot / layer).glob("*.parquet")):
                    if path.stem not in ("units", "words", "positions", "agreement", "free_units"):
                        overlay(path.relative_to(qroot))
                changed_free[layer] = free_table(cfg, v3, quality, stage, layer, widths)
            print(f"{layer}: composed {len(new_units)} supplemental reader units", flush=True)
        for layer in ("l1", "l2", "l5", "l6", "l10", "l10_reviewed"):
            run = read_run(qroot / layer)
            if run["config_hash"] != qhash:
                raise ValueError(f"{layer}: unexpected quality generation")
            if layer == "l1":
                run["sources"]["last_word_placement"] = dict(config=cfg["composition"]["sources"]["last"],
                    sha256={"placements": sha256_file(lroot / "placement/placements.csv")})
            composition = dict(meta)
            if layer in changed_free:
                run["l9_dir"] = str(Path(cfg["paths"]["processed"]) / "l9")
                composition.update(changed_free[layer])
            write_json(stage / layer / "run.json", {**run, "config_hash": chash, "composition": composition})
        activate(out, stage)
    finally:
        if (out / ".cut-current").resolve() != stage.resolve():
            shutil.rmtree(stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    build(Config.load(parser.parse_args().config))
