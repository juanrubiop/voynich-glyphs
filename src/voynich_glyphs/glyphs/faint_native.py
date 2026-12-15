"""Retry complete reader sequences left empty by the current build's fitted L5 model."""

from collections import defaultdict
from dataclasses import replace

import pyarrow.parquet as pq

from voynich_glyphs.glyphs.faint import rescue_page
from voynich_glyphs.glyphs.faint_build import write_json
from voynich_glyphs.glyphs.faint_filter import apply_cut_review
from voynich_glyphs.schema import load_schema, write_parquet


def reader_gaps(cfg, words):
    """Keep identities whose every linked box has an eligible failure, across all physical frames."""
    eligible = set(cfg["faint"]["missing_reasons"])
    readers = cfg["glyphs"]["readers"]
    statuses = {(w["word_id"], w["method"]): w for w in words if w["method"] in readers}
    cols = [f"{rd.lower()}_{field}" for rd in readers for field in ("locus_id", "word_indices")]
    path = cfg.path_of("words") / "words.parquet"
    boxes = pq.read_table(path, columns=["word_id", "folio", "config_hash", *cols])
    if set(boxes["config_hash"].unique().to_pylist()) - {cfg.hash}:
        raise ValueError(f"{path}: L2 words have a different pipeline config hash")
    by_page, blocked, loci = defaultdict(set), set(), {}
    for box in boxes.to_pylist():
        for rd in readers:
            pair = box["word_id"], rd
            lid = box[f"{rd.lower()}_locus_id"]
            indices = tuple(box[f"{rd.lower()}_word_indices"])
            loci[pair] = lid, indices
            keys = {(rd, lid, i) for i in indices}
            status = statuses.get(pair)
            reason = status["status"] if status else "no usable L5 graph"
            if reason in eligible and not (status and status["n_units"]):
                by_page[box["folio"]].update(keys)
            else:
                blocked.update(keys)
    for targets in by_page.values():
        targets.difference_update(blocked)
    return by_page, loci


def apply_faint(cfg, units, words, model):
    """Append reviewed fallback hypotheses and save the exact proposals available to L10."""
    by_page, loci = reader_gaps(cfg, words)
    trans = {(r["reader"], r["locus_id"], r["word_index"]): r for r in pq.read_table(
        cfg.path_of("transcriptions") / "words.parquet",
        columns=["reader", "locus_id", "word_index", "sta_glyphs", "eva_first"]).to_pylist()}
    anchors = defaultdict(list)
    for u in units:
        if u["method"] in cfg["glyphs"]["readers"]:
            anchors[u["folio"]].append(u)

    # Use the same width-only fit as the snapshot fallback. Existing segmentations keep their model.
    width_model = replace(model, shape_weight=0., prototypes={})
    new_units, new_words, decisions, edges = [], [], [], []
    rescued = set()
    for folio in cfg.pilot_folios:
        targets = by_page[folio] - rescued
        if not targets:
            continue
        us, ws, audit = rescue_page(cfg, cfg, folio, targets, trans, width_model,
                                    extra_edges=edges, page_units=anchors[folio])
        us, ws, audit, _ = apply_cut_review(cfg, us, ws, audit, loci)
        for u in us:
            lid, _ = loci[u["word_id"], u["method"]]
            rescued.add((u["method"], lid, u["reader_word_index"]))
        new_units.extend(us)
        new_words.extend(ws)
        decisions.extend(audit)

    dest = cfg.path_of("glyphs") / "faint"
    used = {eid for u in new_units for eid in u["edge_ids"]}
    edges = {e["edge_id"]: e for e in edges if e["edge_id"] in used}
    for name, rows, schema in (("units", new_units, "l5_units"), ("words", new_words, "l5_words"),
                               ("edges", list(edges.values()), "faint_box_edges")):
        write_parquet(rows, load_schema(cfg.path_of("schemas") / f"{schema}.v1.json")[0],
                      dest / f"{name}.parquet", group_by="folio")
    counts = {"eligible_reader_words": len(set().union(*by_page.values())),
              "rescued_reader_words": len(rescued), "added_reader_units": len(new_units)}
    chash = cfg.hash
    write_json(dest / "decisions.json", {"config_hash": chash, **counts,
                                         "decisions": [dict(row, config_hash=chash) for row in decisions]})

    replaced = {(w["word_id"], w["method"]) for w in new_words}
    words[:] = [w for w in words if (w["word_id"], w["method"]) not in replaced]
    words.extend(new_words)
    units.extend(new_units)
    return {u["unit_id"] for u in new_units}, counts
