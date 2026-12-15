"""Compare the same S1 crops under v3 and refined free-unit assignments."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont, ImageOps

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.images import load_s1


def assignments(path, unit_ids=None):
    groups = defaultdict(list)
    filters = [("method", "=", "cc_projection")]
    if unit_ids is not None:
        filters.append(("unit_id", "in", list(unit_ids)))
    for r in pq.read_table(path, filters=filters).to_pylist():
        groups[r["folio"], r["cand_id"]].append(r)
    return groups


def panel(rgb, bounds, rows, palette, alpha):
    x0, y0, x1, y1 = bounds
    crop = rgb[y0:y1, x0:x1].copy()
    for i, row in enumerate(rows):
        rx, ry = row["region_x0"], row["region_y0"]
        x, y = max(x0, rx), max(y0, ry)
        xx, yy = min(x1, rx+row["region_w"]), min(y1, ry+row["region_h"])
        if x >= xx or y >= yy:
            continue
        mask = rle.decode(row["rle"], (row["region_h"], row["region_w"]))[y-ry:yy-ry, x-rx:xx-rx]
        local = crop[y-y0:yy-y0, x-x0:xx-x0]
        if mask.any():
            local[mask] = ((1-alpha) * local[mask] + alpha * palette[i % len(palette)]).astype(np.uint8)
    return Image.fromarray(crop)


def draw_sheet(cfg, labels, ids, before, after, out, titles, unit_caption):
    lookup = {r["unit_id"]: (key, r) for key, rows in before.items() for r in rows}
    opt = labels["qa"]
    pad, alpha = labels["units"]["query_pad_px"], labels["attachments"]["tint_alpha"]
    palette = np.asarray(cfg["registration"]["qa"]["line_palette_bgr"])[:, ::-1]
    tw, th, ch = opt["cell_width_px"], opt["cell_height_px"], opt["caption_height_px"]
    im = Image.new("RGB", (3 * tw, ch + (th + ch) * len(ids)), "white")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=opt["font_size_px"])
    for col, text in enumerate(("S1 scan", *titles)):
        draw.text((col*tw+tw//2, ch//2), text, font=font, anchor="mm", fill="black")
    last_folio = None
    for i, uid in enumerate(ids):
        (folio, cand), r = lookup[uid]
        if folio != last_folio:
            rgb = load_s1(cfg, folio)
            last_folio = folio
        x0, y0 = r["region_x0"], r["region_y0"]
        bounds = (max(0, x0-pad), max(0, y0-pad), min(rgb.shape[1], x0+r["region_w"]+pad),
                  min(rgb.shape[0], y0+r["region_h"]+pad))
        y = ch + (th+ch)*i
        for col, rows in enumerate(([], before[folio, cand], after[folio, cand])):
            tile = ImageOps.contain(panel(rgb, bounds, rows, palette, alpha), (tw, th), Image.Resampling.NEAREST)
            im.paste(tile, (tw*col+(tw-tile.width)//2, y+(th-tile.height)//2))
        draw.text((im.width//2, y+th+ch//2), f"{folio}   ·   {unit_caption} {uid}", fill="black", font=font, anchor="mm")
    out.parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    return out


def sheet(cfg, labels, ids, side_table):
    source = Config.load(cfg.root / cfg["cut_quality"]["source_config"])
    rel = Path("l10_reviewed/free_units.parquet")
    return draw_sheet(cfg, labels, ids, assignments(source.path_of("processed") / rel),
                      assignments(side_table or cfg.path_of("processed") / rel),
                      cfg.path_of("qa") / "free-cuts" / "before-after.png", ("v3 reviewed", "Quality build"), "v3 unit")


def composition_sheet(cfg):
    """Show only the retired and replacement free masks after integrating the new word placements."""
    sources = cfg["composition"]["sources"]
    prior = Config.load(cfg.root / sources["quality"], root=cfg.root)
    v3 = Config.load(cfg.root / sources["v3"], root=cfg.root)
    labels = Config.load(v3.path_of("interim") / "live/labels_reviewed.yaml", root=cfg.root)
    directory = cfg.path_of("processed") / "l10_reviewed"
    delta = json.loads((directory / "run.json").read_text())["composition"]
    retired = delta["retired_vs_quality"]
    before = assignments(prior.path_of("processed") / "l10_reviewed/free_units.parquet", retired)
    after = assignments(directory / "free_units.parquet", delta["new_vs_quality"])
    return draw_sheet(cfg, labels, retired, before, after, cfg.path_of("qa") / "f101v-free-split.png",
                      ("Quality build", "Manuscript v4"), "quality unit")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--labels", default="configs/labels.yaml")
    ap.add_argument("--side-table", type=Path, help="staged free-unit table to inspect during development")
    ap.add_argument("--composition-delta", action="store_true", help="show quality to final v4 free-mask changes")
    ap.add_argument("v3_units", nargs="*", help="v3 reviewed unit IDs to centre each pair of crops on")
    args = ap.parse_args()
    cfg = Config.load(args.config)
    if args.composition_delta:
        print(composition_sheet(cfg))
    elif args.v3_units:
        print(sheet(cfg, Config.load(args.labels), args.v3_units, args.side_table))
    else:
        ap.error("supply one or more v3 unit IDs or --composition-delta")
