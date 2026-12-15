"""Show distinct candidate cuts in S1 context for fingerprinted review."""

import argparse
import csv
from pathlib import Path
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.images import load_s1


def gallery(cfg, directory):
    base = Config.load(cfg.root / cfg["last_words"]["source_config"])
    boxes = {
        w["word_id"]: w
        for w in pq.read_table(
            base.path_of("words") / "words.parquet",
            columns=["word_id", "box_x", "box_y", "box_w", "box_h", "box_index"],
        ).to_pylist()
    }
    groups = defaultdict(list)
    for u in pq.read_table(directory / "proposals.parquet").to_pylist():
        groups[u["folio"], u["cut_fingerprint"]].append(u)
    dest = directory / "review"
    dest.mkdir(exist_ok=True)
    p = cfg["last_word_cuts"]
    size = p["gallery_width"], p["gallery_height"]
    pad, per = p["gallery_context_px"], p["gallery_per_sheet"]
    prev, sheet, index = None, None, []
    for item, ((folio, fp), us) in enumerate(sorted(groups.items()), 1):
        if prev != folio:
            rgb = load_s1(base, folio)
            prev = folio
        rep = next((u["method"] for u in us if u["method"] == "RF"), us[0]["method"])
        us = sorted((u for u in us if u["method"] == rep), key=lambda u: u["position"])
        first = us[0]
        x, y, w, h = (first["region_" + k] for k in ("x0", "y0", "w", "h"))
        xx, yy = max(0, x - pad), max(0, y - pad)
        crop = Image.fromarray(rgb[yy : y + h + pad, xx : x + w + pad].copy())
        painted = crop.copy()
        painted_arr = np.array(painted)
        palette = [(0, 150, 230), (240, 75, 60), (0, 175, 95), (170, 80, 230), (255, 145, 0)]
        for idx, u in enumerate(us):
            mask = rle.decode(u["rle"], (h, w))
            arr = painted_arr[y - yy : y + h - yy, x - xx : x + w - xx]
            arr[mask] = np.uint8(0.22 * arr[mask] + 0.78 * np.array(palette[idx % len(palette)]))
        painted = Image.fromarray(painted_arr)
        b = boxes[first["word_id"]]
        bx, by, bw, bh = (b["box_" + k] for k in ("x", "y", "w", "h"))
        ImageDraw.Draw(crop).rectangle((bx - xx, by - yy, bx + bw - xx, by + bh - yy), outline=(40, 100, 255))
        start = (item - 1) % per
        if start == 0:
            sheet = Image.new("RGB", (2 * size[0], per * (size[1] + 18)), "white")
        oy = start * (size[1] + 18)
        title = f"{item}    {folio}  box {b['box_index']}  {rep}   " + " ".join(u["label"] for u in us)
        ImageDraw.Draw(sheet).text((3, oy), title, fill=(10, 10, 10))
        for col, im in enumerate((crop, painted)):
            im.thumbnail(size, Image.Resampling.LANCZOS)
            sheet.paste(im, (col * size[0], oy + 18))
        index.append([item, folio, b["box_index"], first["hypothesis_source"], fp, first["config_hash"], cfg.hash])
        if start + 1 == per or item == len(groups):
            sheet.crop((0, 0, sheet.width, oy + 18 + size[1])).save(
                dest / f"review-{(item - 1) // per + 1:02}.jpg", quality=92
            )
    with (dest / "index.csv").open("w") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            ["item", "folio", "box_index", "hypothesis_source", "fingerprint", "unit_config_hash", "config_hash"]
        )
        writer.writerows(index)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    gallery(Config.load(args.config), args.directory)
