"""Render a native S1 strip before and after word-box supplementation for one locus."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import median

import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from voynich_glyphs.config import Config
from voynich_glyphs.images import load_s1


def sheet(rgb, old, added, gaps, locus, heights):
    image = Image.fromarray(rgb)
    target = [r for r in added if r["line_id"] == locus]
    if not target:
        raise ValueError(f"{locus}: no placed word to locate the image strip")
    pad = heights * median(r["h"] for r in target)
    half = (max(0, math.floor(min(r["x"] for r in target) - pad)),
            max(0, math.floor(min(r["y"] for r in target) - pad)),
            min(image.width, math.ceil(max(r["x"] + r["w"] for r in target) + pad)),
            min(image.height, math.ceil(max(r["y"] + r["h"] for r in target) + pad)))
    original = image.crop(half)
    annotated = original.copy()
    draw = ImageDraw.Draw(annotated)
    for group, color in [(old, "#1a95bf"), (target, "#c01a6c")]:
        for r in group:
            x, y = round(r["x"] - half[0]), round(r["y"] - half[1])
            xx, yy = x + round(r["w"]), y + round(r["h"])
            if x >= original.width or y >= original.height or xx < 0 or yy < 0:
                continue
            draw.rectangle((x, y, xx, yy), outline=color, width=2)
            if group is target:
                draw.text((x, yy), f"{r['source_word_index']} {r['box_text']}", fill=color,
                          stroke_width=1, stroke_fill="white")
    out = Image.new("RGB", (original.width, original.height * 2 + 56), "white")
    draw = ImageDraw.Draw(out)
    draw.text((8, 6), f"{locus}  |  Native S1 pixels  |  Unplaced source indices: {gaps or 'none'}", fill="black")
    out.paste(original, (0, 25))
    draw.text((8, original.height + 30), "Blue = existing boxes. Magenta = supplemental boxes and source indices.",
              fill="black")
    out.paste(annotated, (0, original.height + 56))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Model fill source config")
    parser.add_argument("--frame", required=True)
    parser.add_argument("--locus", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = Config.load(args.config)
    fill = cfg["model_fill"]
    filt = [("folio", "=", args.frame)]
    old = pq.read_table(cfg.root / fill["baseline_boxes"], filters=filt).to_pylist()
    added = pq.read_table(cfg.path_of("registration") / "boxes.parquet", filters=filt).to_pylist()
    with (cfg.path_of("qa") / "model_fill" / f"{args.frame}.csv").open(newline="") as fh:
        gaps = [r["word_index"] for r in csv.DictReader(fh) if r["locus_id"] == args.locus and r["result"] != "placed"]
    img = sheet(load_s1(cfg, args.frame), old, added, ", ".join(gaps), args.locus, fill["context_heights"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    img.save(args.out)
