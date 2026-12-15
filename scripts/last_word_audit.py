"""Audit boxed gaps against S1/L3/L4 and unboxed gaps against saved S1 placement views."""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copyfile

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from scripts.faint_diagnosis import sheet_rows, write_csv
from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.images import checked_path, s1_key
from voynich_glyphs.sources.http import sha256_file


def inventory(src):
    readers = src["glyphs"]["readers"]
    cols = ["word_id", "folio", "box_index", "illustration", "box_x", "box_y", "box_w", "box_h",
            "x", "y", "w", "h", "polygon_x", "polygon_y"]
    for rd in readers:
        cols.extend(f"{rd.lower()}_{k}" for k in ("locus_id", "word_indices", "alignment"))
    boxes = {}
    links = defaultdict(list)
    for box in pq.read_table(src.path_of("words") / "words.parquet", columns=cols).to_pylist():
        wid = box["word_id"]
        boxes[wid] = box
        for rd in readers:
            prefix = rd.lower()
            for idx in box[f"{prefix}_word_indices"]:
                links[rd, box[f"{prefix}_locus_id"], idx].append(wid)
    with (src.path_of("processed") / "comparison_l10/missing_words.csv").open(newline="") as stream:
        gaps = [r for r in csv.DictReader(stream) if r["build"] == "l10_reviewed"]
    if {r["config_hash"] for r in gaps} != {src.hash}:
        raise ValueError("reviewed inventory does not match the baseline config")
    for r in gaps:
        r["word_index"] = int(r["word_index"])
        r["box_ids"] = " ".join(sorted(links[key(r)]))
        # The common renderer accepts the originating comparison reason in this field.
        r["l5_reason"] = r["reason"]
    return boxes, gaps


def key(r):
    return r["reader"], r["locus_id"], r["word_index"]


def select_sample(gaps, params):
    """Stratify by logical folio and failure, without double-counting reader alternatives."""
    by_box = defaultdict(list)
    for r in gaps:
        for wid in r["box_ids"].split():
            by_box[wid].append(r)
    top = {f for f, _ in Counter(r["folio"] for r in gaps).most_common(params["top_folios"])}
    strata = defaultdict(set)
    for wid, rows in by_box.items():
        for r in rows:
            group = r["folio"] if r["folio"] in top else ""
            strata[group, r["reason"]].add(wid)
    selected, seen = [], set()
    for (group, reason), wids in sorted(strata.items(), key=lambda s: (not s[0][0], *s[0])):
        n = 0
        for wid in sorted(wids, key=lambda w: hashlib.sha256(f"{params['seed']}:{w}".encode()).digest()):
            ids = {key(r) for r in by_box[wid]}
            if ids & seen:
                continue
            seen.update(ids)
            selected.append((wid, by_box[wid]))
            n += 1
            if n == params["per_folio_reason" if group else "other_per_reason"]:
                break
    return selected


def claimed_context(page, box, units, reader, exclude, params):
    """Show the surrounding writing and all same-reader masks owned by other words."""
    x = int(box["box_x"])
    y = int(box["box_y"])
    right = int(np.ceil(box["box_x"] + box["box_w"]))
    bottom = int(np.ceil(box["box_y"] + box["box_h"]))
    pad = round(box["box_h"] * params["ownership_context_heights"])
    left, top = max(0, x - pad), max(0, y - pad)
    rect = (left, top, min(page.width, right + pad), min(page.height, bottom + pad))
    view = page.crop(rect).convert("RGB")
    claimed = Image.new("1", view.size)
    for u in units:
        if (u["method"] != reader or u["word_id"] in exclude or u["x_max"] < left or
                u["y_max"] < top or u["x_min"] >= rect[2] or u["y_min"] >= rect[3]):
            continue
        mask = Image.fromarray(rle.decode(u["rle"], (u["region_h"], u["region_w"])))
        offset = u["region_x0"] - left, u["region_y0"] - top
        claimed.paste(1, (*offset, offset[0] + mask.width, offset[1] + mask.height), mask)
    tinted = Image.blend(view, Image.new("RGB", view.size, "#a611e0"), 0.65)
    view.paste(tinted, mask=claimed)
    local = (x - left, y - top, right - left, bottom - top)
    claim_px = int(np.asarray(claimed.crop(local), dtype=bool).sum())
    ImageDraw.Draw(view).rectangle(local, outline="deepskyblue", width=2)
    return view, claim_px


def add_ownership(src, panels, boxes, params):
    width, height = params["panel_width"], params["panel_height"]
    by_page = defaultdict(list)
    for number, row_im, fields in panels:
        by_page[fields["folio"]].append((number, row_im, fields))
    columns = ["word_id", "method", "region_x0", "region_y0", "region_w", "region_h", "rle",
               "x_min", "x_max", "y_min", "y_max"]
    result = []
    for folio, rows in by_page.items():
        units = pq.read_table(src.path_of("processed") / "l10_reviewed/units.parquet", columns=columns,
                              filters=[("folio", "=", folio), ("method", "in", src["glyphs"]["readers"])]).to_pylist()
        with Image.open(checked_path(src, s1_key(src, folio))) as page:
            for number, original, fields in rows:
                wid = fields["word_id"]
                reader = fields["reader"]
                exclude = set(fields["linked_box_ids"].split())
                context, px = claimed_context(page, boxes[wid], units, reader, exclude, params)
                ratio = min(width / context.width, height / context.height)
                context = context.resize((max(1, round(ratio * context.width)), max(1, round(ratio * context.height))),
                                         Image.Resampling.LANCZOS)
                row = Image.new("RGB", (original.width + width, original.height), "white")
                row.paste(original)
                row.paste(context, (original.width + (width - context.width) // 2, 20 + (height - context.height) // 2))
                ImageDraw.Draw(row).text((original.width + 2, 1), f"{reader} other-word px in rectangle: {px}",
                                         fill="black")
                result.append((number, row, fields))
    return sorted(result)


def audit(side, src):
    if side.path_of("processed").resolve() == src.path_of("processed").resolve():
        raise ValueError("audit requires a separate output directory")
    params = side["last_word_audit"]
    reviews = Config.load(side.root / params["review_config"])
    out = side.path_of("processed") / "audit"
    out.mkdir(parents=True, exist_ok=True)
    boxes, gaps = inventory(src)
    samples = select_sample(gaps, params)
    panels = add_ownership(src, sheet_rows(src, params, boxes, samples), boxes, params)
    rhash, = {r["recover_config_hash"] for r in gaps}
    provenance = dict(config_hash=side.hash, baseline_config_hash=src.hash,
                      baseline_recover_config_hash=rhash, audit_review_hash=reviews.hash)
    decisions, seen_reviews = [], set()
    n = params["rows_per_sheet"]
    by_id = dict(samples)
    normal, low = src["glyphs"]["threshold"], min(src["strokes"]["s1_thresholds"])
    for start in range(0, len(panels), n):
        group = panels[start:start + n]
        width, height = group[0][1].size
        sheet = Image.new("RGB", (width, 25 + height * len(group)), "white")
        labels = ["S1: registered box blue, snap red", f"L3: {normal:g} white, {low:g}-only ochre",
                  f"L4 {normal:g}: raw pink, pruned green", f"L4 {low:g}: raw pink, pruned green",
                  "Wider S1: other word units in purple"]
        for j, label in enumerate(labels):
            ImageDraw.Draw(sheet).text((j * params["panel_width"] + 1, 3), label, fill="black")
        path = out / f"linked-{start // n + 1:02}.png"
        for j, (number, row_im, fields) in enumerate(group):
            sheet.paste(row_im, (0, 25 + j * height))
            wid = fields["word_id"]
            review = reviews["linked_reviews"].get(wid)
            if review:
                seen_reviews.add(wid)
            for r in by_id[wid]:
                decisions.append(decision(r, number, path.name, wid, review))
        sheet.save(path)
    if set(reviews["linked_reviews"]) != seen_reviews:
        raise ValueError("a configured S1 review is absent from the sample")
    gap_index = {key(r): r for r in gaps}
    for entry in reviews["archive_reviews"]:
        source = side.root / entry["source"]
        if sha256_file(source) != entry["sha256"]:
            raise ValueError(f"{source}: changed S1 placement view")
        path = out / source.name
        copyfile(source, path)
        companion = entry.get("companion")
        if companion:
            extra = side.root / companion["source"]
            if sha256_file(extra) != companion["sha256"]:
                raise ValueError(f"{extra}: changed companion view")
            copyfile(extra, out / extra.name)
        for rd, idx in entry["identities"]:
            r = gap_index[rd, entry["locus_id"], idx]
            if r["box_ids"]:
                raise ValueError(f"{key(r)}: expected an unboxed word")
            decisions.append(decision(r, "", path.name, "", entry["review"],
                                      extra.name if companion else ""))
    if len({key(r) for r in decisions}) != len(decisions):
        raise ValueError("a missing reader word was sampled more than once")
    write_csv(out / "decisions.csv", decisions, provenance)
    print(Counter(r["reason"] for r in decisions))


def decision(row, item, sheet, wid, review, companion=""):
    reason, detail = review or ["awaiting S1 review", ""]
    return dict(reader=row["reader"], folio=row["folio"], locus_id=row["locus_id"], word_index=row["word_index"],
                baseline_reason=row["reason"], reason=reason, evidence=detail, sheet=sheet, item=item,
                companion_sheet=companion, reviewed_box=wid, linked_boxes=row["box_ids"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    side = Config.load(args.config)
    audit(side, Config.load(side.root / side["last_words"]["source_config"]))
