"""Look up boxed L5 gaps at L10 and make section-stratified S1, L3 and L4 sheets."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import yaml
from PIL import Image, ImageDraw

from voynich_glyphs import rle
from voynich_glyphs.config import Config, hash_config
from voynich_glyphs.glyphs.faint_inventory import inventory
from voynich_glyphs.images import checked_path, s1_key


def sample(boxes, rows, params):
    by_word = defaultdict(list)
    for r in rows:
        if r["still_missing"]:
            for wid in r["box_ids"].split():
                by_word[wid].append(r)
    by_section = defaultdict(list)
    for wid in by_word:
        by_section[boxes[wid]["illustration"]].append(wid)
    samples = []
    seen = set()
    for _, wids in sorted(by_section.items()):
        count = 0
        for wid in sorted(wids, key=lambda w: hashlib.sha256(f"{params['seed']}:{w}".encode()).digest()):
            ids = {(r["reader"], r["locus_id"], r["word_index"]) for r in by_word[wid]}
            if seen & ids:
                continue
            seen.update(ids)
            samples.append((wid, by_word[wid]))
            count += 1
            if count == params["per_section"]:
                break
    return samples


def write_csv(path, rows, provenance):
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[*rows[0], *provenance])
        writer.writeheader()
        writer.writerows(dict(r, **provenance) for r in rows)


def evidence_panels(page, box, masks, edges, normal, low, params):
    """All four panels use the same S1 window and orientation."""
    wid = box["word_id"]
    pad = round(box["box_h"] * params["context_heights"])
    points = list(zip(box["polygon_x"], box["polygon_y"]))
    bx, by, bw, bh = (box[k] for k in ("box_x", "box_y", "box_w", "box_h"))
    orig = [bx, by, bx + bw, by + bh]
    rect = (max(0, int(min(orig[0], box["x"])) - pad), max(0, int(min(orig[1], box["y"])) - pad),
            min(page.width, int(max(orig[2], box["x"] + box["w"])) + pad + 1),
            min(page.height, int(max(orig[3], box["y"] + box["h"])) + pad + 1))
    x0, y0 = rect[:2]
    crop = page.crop(rect).convert("RGB")
    context = crop.copy()
    pen = ImageDraw.Draw(context)
    pen.rectangle((orig[0] - x0, orig[1] - y0, orig[2] - x0, orig[3] - y0), outline="deepskyblue", width=2)
    pen.line([(x - x0, y - y0) for x, y in points + points[:1]], fill="tomato", width=2)
    # Mask comparison in the saved L3 region. White pixels survive both thresholds.
    mask_view = Image.new("RGB", crop.size, "#171717")
    for thr, colour in [(low, "#99713e"), (normal, "white")]:
        m = masks.get((wid, thr))
        if m:
            binary = rle.decode(m["rle"], (m["h"], m["w"]))
            x, y = m["x0"] - x0, m["y0"] - y0
            mask_view.paste(colour, (x, y, x + m["w"], y + m["h"]), Image.fromarray(binary))
    panels = [context, mask_view]
    for thr in [normal, low]:
        view = Image.blend(crop, Image.new("RGB", crop.size, "black"), 0.68)
        draw = ImageDraw.Draw(view)
        for pruned, colour in [(False, "#fd69d4"), (True, "#33ff90")]:
            for edge in edges[wid, thr, pruned]:
                path = [(x - x0, y - y0) for x, y in zip(edge["path_x"], edge["path_y"])]
                draw.line(path, fill=colour, width=2)
        panels.append(view)
    return panels


def sheet_rows(cfg, params, boxes, samples):
    width, height = params["panel_width"], params["panel_height"]
    base = cfg.path_of("processed")
    source, normal = cfg["glyphs"]["source"], cfg["glyphs"]["threshold"]
    low = min(cfg["strokes"]["s1_thresholds"])
    filters = [("source", "=", source), ("threshold", "in", [low, normal])]
    trans = {(r["reader"], r["locus_id"], r["word_index"]): r for r in pq.read_table(
        cfg.path_of("transcriptions") / "words.parquet",
        columns=["reader", "locus_id", "word_index", "sta_glyphs", "eva_first"]).to_pylist()}

    by_page = defaultdict(list)
    for number, (wid, gaps) in enumerate(samples, 1):
        by_page[boxes[wid]["folio"]].append((number, wid, gaps))
    output = []
    for folio, items in by_page.items():
        ids = [wid for _, wid, _ in items]
        wh = [*filters, ("folio", "=", folio), ("word_id", "in", ids)]
        masks = {(r["word_id"], r["threshold"]): r for r in pq.read_table(base / "l3/masks.parquet",
                 columns=["word_id", "threshold", "x0", "y0", "w", "h", "rle"], filters=wh).to_pylist()}
        edges = defaultdict(list)
        for e in pq.read_table(base / "l4/edges.parquet",
                               columns=["word_id", "threshold", "pruned", "path_x", "path_y"],
                               filters=wh).to_pylist():
            edges[e["word_id"], e["threshold"], e["pruned"]].append(e)
        with Image.open(checked_path(cfg, s1_key(cfg, folio))) as page:
            for number, wid, gaps in items:
                box = boxes[wid]
                panels = evidence_panels(page, box, masks, edges, normal, low, params)
                row_im = Image.new("RGB", (4 * width, height + 34), "white")
                draw = ImageDraw.Draw(row_im)
                # Display one affected reader, preferring RF. Preserve every affected identity in the CSV.
                ref = min(gaps, key=lambda r: (r["reader"] != "RF", r["reader"], r["word_index"]))
                rd = ref["reader"]
                seq = [trans[rd, ref["locus_id"], i] for i in box[f"{rd.lower()}_word_indices"]]
                n_labels = sum(len(t["sta_glyphs"]) for t in seq)
                heading = (f"{number:02}  {box['illustration']}  {folio} box {box['box_index']}  "
                           f"{rd} {ref['locus_id']}[{ref['word_index']}]  /{' '.join(t['eva_first'] for t in seq)}/  "
                           f"{n_labels} labels  {box[f'{rd.lower()}_alignment']}  |  raw/pruned edges "
                           + "   ".join(f"{thr:g}: {len(edges[wid, thr, False])}/{len(edges[wid, thr, True])}"
                                        for thr in [normal, low]))
                draw.text((2, 1), heading, fill="black")
                for j, panel in enumerate(panels):
                    ratio = min(width / panel.width, height / panel.height)
                    method = Image.Resampling.NEAREST if j == 1 else Image.Resampling.LANCZOS
                    tile = panel.resize((max(1, round(ratio * panel.width)), max(1, round(ratio * panel.height))), method)
                    row_im.paste(tile, (j * width + (width - tile.width) // 2, 20 + (height - tile.height) // 2))
                fields = dict(item=number, folio=folio, section=box["illustration"], box=box["box_index"], word_id=wid,
                              reader=rd, locus_id=ref["locus_id"], word_index=ref["word_index"],
                              l5_reason=ref["l5_reason"], alignment=box[f"{rd.lower()}_alignment"], n_labels=n_labels,
                              edges_raw=len(edges[wid, normal, False]), edges_pruned=len(edges[wid, normal, True]),
                              edges_low_pruned=len(edges[wid, low, True]), linked_box_ids=ref["box_ids"],
                              missing_ids=" ".join(f"{r['reader']}/{r['locus_id']}/{r['word_index']}" for r in gaps))
                output.append((number, row_im, fields))
    return sorted(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Side build (output only)")
    parser.add_argument("--source-config", type=Path, help="override the baseline in faint.source_config")
    parser.add_argument("--settings", type=Path, default=Path("configs/faint_diagnosis.yaml"))
    args = parser.parse_args()
    side = Config.load(args.config)
    src = Config.load(args.source_config or side.root / side["faint"]["source_config"])
    if side.path_of("processed").resolve() == src.path_of("processed").resolve():
        raise ValueError("use a separate side build")
    dest = side.path_of("processed") / "qa" / "diagnosis"
    dest.mkdir(parents=True, exist_ok=True)
    params = yaml.safe_load(args.settings.read_text())
    run = json.loads((src.path_of("processed") / "l10/run.json").read_text())
    provenance = {
        "config_hash": side.hash,
        "baseline_config_hash": run["config_hash"],
        "baseline_recover_config_hash": run["recover_config_hash"],
        "diagnosis_config_hash": hash_config(params),
    }
    if run["config_hash"] != side["faint"]["source_hash"]:
        raise ValueError("The L10 snapshot differs from the configured baseline")
    boxes, rows = inventory(src, side["faint"])
    write_csv(dest / "boxed-gaps.csv", rows, provenance)
    print(Counter((r["reader"], r["still_missing"]) for r in rows), flush=True)
    selected = sheet_rows(src, params, boxes, sample(boxes, rows, params))
    write_csv(dest / "sample.csv", [fields for _, _, fields in selected], provenance)
    n = params["rows_per_sheet"]
    for start in range(0, len(selected), n):
        group = selected[start:start + n]
        width, height = group[0][1].size
        sheet = Image.new("RGB", (width, 25 + height * len(group)), "white")
        normal = src["glyphs"]["threshold"]
        low = min(src["strokes"]["s1_thresholds"])
        labels = ["S1: box blue, snap red", f"L3: {normal:g} white, {low:g}-only ochre",
                  f"L4 {normal:g}: raw pink, pruned green", f"L4 {low:g}: raw pink, pruned green"]
        for j, label in enumerate(labels):
            ImageDraw.Draw(sheet).text((j * params["panel_width"] + 1, 3), label, fill="black")
        for j, (_, row_im, _) in enumerate(group):
            sheet.paste(row_im, (0, 25 + j * height))
        sheet.save(dest / f"diagnosis-{start // n + 1:02}.png")


if __name__ == "__main__":
    main()
