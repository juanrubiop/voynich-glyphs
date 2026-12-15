"""Locate boxed L5 gaps against the saved reader units after L10 recovery."""

import csv
from collections import defaultdict

import pyarrow.parquet as pq


def inventory(cfg, policy):
    """Use actual unit indices to follow partial splits, merged boxes and shared transcription IDs."""
    base = cfg.path_of("processed")
    readers = cfg["glyphs"]["readers"]
    eligible = set(policy["missing_reasons"])
    cols = ["word_id", "folio", "box_index", "illustration", "box_x", "box_y", "box_w", "box_h",
            "x", "y", "w", "h", "polygon_x", "polygon_y"]
    for rd in readers:
        cols.extend(f"{rd.lower()}_{key}" for key in ["locus_id", "word_indices", "alignment"])
    boxes = {w["word_id"]: w for w in pq.read_table(base / "l2/words.parquet", columns=cols).to_pylist()}
    links = defaultdict(list)
    for wid, w in boxes.items():
        for rd in readers:
            for idx in w[f"{rd.lower()}_word_indices"]:
                links[rd, w[f"{rd.lower()}_locus_id"], idx].append(wid)
    with (base / "comparison/missing_words.csv").open() as fh:
        reasons = {(r["reader"], r["locus_id"], int(r["word_index"])): r["reason"]
                   for r in csv.DictReader(fh)
                   if r["build"] == policy["inventory_build"] and r["config_hash"] == policy["source_hash"]
                   and set(r["reason"].split(" / ")) <= eligible}
    remaining = set(reasons)
    pf = pq.ParquetFile(base / "l10/units.parquet")
    for batch in pf.iter_batches(columns=["word_id", "method", "reader_word_index"]):
        for u in batch.to_pylist():
            rd = u["method"]
            if rd in readers:
                remaining.discard((rd, boxes[u["word_id"]][f"{rd.lower()}_locus_id"], u["reader_word_index"]))
    # Retain every original gap, including all its linked boxes, in the machine-readable inventory.
    rows = []
    for key in sorted(reasons):
        rd, lid, i = key
        wids = links[key]
        if not wids:
            raise ValueError(f"{key} has a graph gap in the input inventory but no L2 link")
        rows.append(dict(reader=rd, locus_id=lid, word_index=i, l5_reason=reasons[key],
                         still_missing=key in remaining, box_ids=" ".join(wids)))
    return boxes, rows
