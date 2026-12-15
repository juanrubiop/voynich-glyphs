"""Show native S1 word crops beside the three readers' colored L5 unit masks."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, PngImagePlugin

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.images import l0_sha, load_s1, s1_key

COLORS = [(0, 100, 236), (224, 52, 48), (0, 153, 113), (160, 68, 198), (227, 140, 0), (0, 151, 185)]


def overlay(crop, bounds, units):
    """Intersect each decoded unit with the L2 box in full-resolution S1 coordinates."""
    out = crop.copy()
    x, y, xx, yy = bounds
    visible = 0
    for u in units:
        ux, uy = u["region_x0"], u["region_y0"]
        mask = rle.decode(u["rle"], (u["region_h"], u["region_w"]))
        a, b = max(ux, x), max(uy, y)
        c, d = min(ux + mask.shape[1], xx), min(uy + mask.shape[0], yy)
        if a >= c or b >= d:
            continue
        selected = mask[b-uy:d-uy, a-ux:c-ux]
        if selected.any():
            region = out[b-y:d-y, a-x:c-x]
            color = np.asarray(COLORS[u["position"] % len(COLORS)])
            region[selected] = (region[selected] + 3 * color) // 4
            visible += 1
    return out, visible


def read(path, columns, filters):
    return pq.read_table(path, columns=columns.split(), filters=filters).to_pylist()


def frame_rows(cfg, frame, source, show_all, run_hash):
    gc = cfg["glyphs"]
    page = [("folio", "=", frame)]
    boxes = read(cfg.path_of("registration") / "boxes.parquet",
                 "box_index box_text line_id source_reader source_word_index it_locus_id it_word_index "
                 "source_config_hash config_hash s1_image_id", [*page, ("box_source", "=", source)])
    if not boxes:
        return []
    boxes = {b["box_index"]: b for b in boxes}
    words = read(cfg.path_of("words") / "words.parquet", "box_index word_id x y w h config_hash",
                 [*page, ("box_index", "in", list(boxes))])
    if {w["box_index"] for w in words} != set(boxes):
        raise ValueError(f"{frame}: an L1 box does not have an L2 word")
    filters = [*page, ("source", "=", gc["source"]), ("threshold", "=", float(gc["threshold"])),
               ("method", "in", gc["readers"]), ("word_id", "in", [w["word_id"] for w in words])]
    summaries = read(cfg.path_of("glyphs") / "words.parquet", "word_id method n_units status config_hash", filters)
    by_method = {(s["word_id"], s["method"]): s for s in summaries}
    if not show_all:
        def score(w):
            counts = [by_method.get((w["word_id"], rd), {}).get("n_units", 0) for rd in gc["readers"]]
            return sum(n > 0 for n in counts), sum(counts), w["box_index"]
        ranked = sorted(words, key=score)
        words = [ranked[0]] + ([ranked[-1]] if len(ranked) > 1 else [])
    filters[-1] = ("word_id", "in", [w["word_id"] for w in words])
    masks = read(cfg.path_of("glyphs") / "units.parquet",
                 "word_id method position region_x0 region_y0 region_w region_h rle config_hash", filters)
    if {r["config_hash"] for r in [*boxes.values(), *words, *summaries, *masks]} != {run_hash}:
        raise ValueError(f"{frame}: L1, L2 or L5 does not match the recorded L5 run")
    by_unit = defaultdict(list)
    for u in masks:
        by_unit[u["word_id"], u["method"]].append(u)
    canvas = cfg.page(frame)["s1_image_id"]
    if {b["s1_image_id"] for b in boxes.values()} != {canvas}:
        raise ValueError(f"{frame}: source images differ")
    rgb = load_s1(cfg, frame)
    height, width = rgb.shape[:2]
    rows = []
    for w in sorted(words, key=lambda row: row["box_index"]):
        box = boxes[w["box_index"]]
        x, y = max(0, math.floor(w["x"])), max(0, math.floor(w["y"]))
        xx, yy = min(width, math.ceil(w["x"]+w["w"])), min(height, math.ceil(w["y"]+w["h"]))
        if x >= xx or y >= yy:
            raise ValueError(f"{frame}: empty crop for {w['word_id']}")
        bounds = (x, y, xx, yy)
        crop = rgb[y:yy, x:xx].copy()
        panels = [("Native S1", crop)]
        reports = {}
        for rd in gc["readers"]:
            key = w["word_id"], rd
            units = sorted(by_unit[key], key=lambda u: u["position"])
            summary = by_method.get(key, {"n_units": 0, "status": "no L5 row"})
            if summary["n_units"] != len(units):
                raise ValueError(f"Inconsistent L5 word and unit counts for {key}")
            pic, visible = overlay(crop, bounds, units)
            reports[rd] = dict(units=len(units), visible_in_crop=visible, status=summary["status"])
            detail = summary["status"] if visible == len(units) else f"{visible} in crop, {summary['status']}"
            panels.append((f"{rd}  {len(units)}  {detail}", pic))
        record = dict(frame=frame, s1_image_id=canvas, s1_sha256=l0_sha(cfg)[s1_key(cfg, frame)],
                      box_source=source, source_config_hash=box["source_config_hash"], box_index=w["box_index"],
                      source_reader=box["source_reader"] or cfg["registration"]["boxes"]["bridge_reader"],
                      locus=box["it_locus_id"] or box["line_id"], word_index=box["source_word_index"]
                      if box["source_word_index"] is not None else box["it_word_index"],
                      text=box["box_text"], word_id=w["word_id"], bounds=bounds, readers=reports)
        rows.append((record, panels))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/manuscript_v2_fill.yaml"))
    parser.add_argument("--frames", nargs="+", required=True, help="Physical S1 frames")
    parser.add_argument("--box-source", default="model_fill")
    parser.add_argument("--all", action="store_true", help="Show every selected box. Default shows the smallest "
                        "and largest reader coverage and unit totals per frame.")
    parser.add_argument("--out", type=Path, required=True, help="Output PNG with embedded S1 provenance")
    args = parser.parse_args()
    cfg = Config.load(args.config)
    if args.out.suffix.lower() != ".png" or cfg["glyphs"]["source"] != "S1":
        parser.error("Native S1 glyph data and a PNG output are required")
    run_hash = json.loads((cfg.path_of("glyphs") / "run.json").read_text())["config_hash"]
    rows = [row for frame in dict.fromkeys(args.frames)
            for row in frame_rows(cfg, frame, args.box_source, args.all, run_hash)]
    if not rows:
        parser.error("No boxes from this source in the selected frames")
    cw, rh = 240, 136
    sheet = Image.new("RGB", (cw*(len(cfg["glyphs"]["readers"])+1), 46+rh*len(rows)), "white")
    pen = ImageDraw.Draw(sheet)
    pen.text((6, 4), f"Native S1 word crops and L5 reader masks   |   {args.box_source}   |   build {run_hash}",
             fill="black")
    pen.text((6, 22), "Color follows unit order. Each panel shows the same L2 crop. Counts include all units.",
             fill="black")
    for idx, (r, panels) in enumerate(rows):
        top = 46 + idx*rh
        title = (f"{r['frame']}  |  {r['source_reader']} {r['locus']} [{r['word_index']}]  {r['text']}"
                 f"   |   S1 {r['s1_image_id']}  {tuple(r['bounds'])}   |   L2 {r['word_id']}")
        pen.line((0, top, sheet.width, top), fill="#aeb6c1")
        pen.text((6, top+3), title, fill="black")
        for col, (name, pixels) in enumerate(panels):
            px = col*cw+6
            pen.text((px, top+21), name, fill="black")
            im = Image.fromarray(pixels)
            scale = min((cw-12)/im.width, (rh-42)/im.height)
            size = max(1, round(im.width*scale)), max(1, round(im.height*scale))
            im = im.resize(size, Image.Resampling.NEAREST if scale > 1 else Image.Resampling.LANCZOS)
            sheet.paste(im, (px, top+38))
    info = PngImagePlugin.PngInfo()
    info.add_text("provenance", json.dumps(dict(build_config_hash=run_hash, loaded_config_hash=cfg.hash,
                  source=cfg["glyphs"]["source"], threshold=cfg["glyphs"]["threshold"], words=[r for r, _ in rows])))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, pnginfo=info)
    print(f"{len(rows)} L2 crops in {args.out}")


if __name__ == "__main__":
    main()
