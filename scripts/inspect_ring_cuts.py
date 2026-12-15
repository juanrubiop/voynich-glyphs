"""Pair RF A1 cuts over the same S1 crop in v3 and in a saved cut-quality build."""

import argparse
from collections import Counter

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from scripts.compare_ring_glyphs import enclosed_ink_loop
from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.glyphs.faint_build import write_json
from voynich_glyphs.images import load_s1


def pair_panel(image, old, new, size, pad):
    """Use a common bounding box and identical scale, even when the new unit is much smaller."""
    x = max(0, int(min(old["x_min"], new["x_min"])) - pad)
    y = max(0, int(min(old["y_min"], new["y_min"])) - pad)
    xx = min(image.shape[1], int(max(old["x_max"], new["x_max"])) + pad)
    yy = min(image.shape[0], int(max(old["y_max"], new["y_max"])) + pad)
    result = Image.new("RGB", (size * 2, size), "white")
    for n, u in enumerate((old, new)):
        crop = image[y:yy, x:xx].copy()
        rows, cols = np.nonzero(rle.decode(u["rle"], (u["region_h"], u["region_w"])))
        rows += u["region_y0"] - y
        cols += u["region_x0"] - x
        crop[rows, cols] = .45 * crop[rows, cols] + .55 * np.array([255, 18, 8])
        tile = Image.fromarray(crop)
        scale = (size - 3) / max(tile.size)
        tile = tile.resize((max(1, round(tile.width * scale)), max(1, round(tile.height * scale))),
                           Image.Resampling.NEAREST if scale >= 1 else Image.Resampling.LANCZOS)
        result.paste(tile, (n * size + (size - tile.width) // 2, (size - tile.height) // 2))
    return result


def fleck_counts(pairs, min_component_px):
    """Count small secondary components across paired RF positions in the same S1 frame."""
    counts = {group: {side: Counter() for side in ("before", "after")}
              for group in ("all_a1", "changed_a1", "changed_other_rf")}
    lost = 0
    same = ("word_id", "position", "reader_word_index", "label", "region_x0", "region_y0", "region_w", "region_h")
    for old, new in pairs:
        if any(old[k] != new[k] for k in same):
            raise ValueError("RF positions or source regions differ between builds")
        changed = old["rle"] != new["rle"]
        groups = ["all_a1"] if old["label"] == "A1" else []
        if changed:
            if old["label"] == "A1":
                groups.append("changed_a1")
                lost += int(enclosed_ink_loop(old) and not enclosed_ink_loop(new))
            else:
                groups.append("changed_other_rf")
        if not groups:
            continue
        for side, unit in (("before", old), ("after", new)):
            mask = rle.decode(unit["rle"], (unit["region_h"], unit["region_w"])).astype(np.uint8)
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            areas = np.sort(stats[1:, cv2.CC_STAT_AREA])
            measures = dict(units=1, with_flecks=int(np.any(areas[:-1] < min_component_px)),
                            components=len(areas), secondary_pixels=int(areas[:-1].sum()), area=int(areas.sum()))
            for group in groups:
                counts[group][side].update(measures)
    return dict(counts=counts, previously_closed_a1_lost=lost, min_component_px=min_component_px)


def sheet(cfg, layer, per_page):
    source = Config.load(cfg.root / cfg["cut_quality"]["source_config"])
    pages = cfg["cut_quality"]["rings"]["folios"]
    size = cfg["glyphs"]["qa"]["tile_px"]
    pad = cfg["glyphs"]["qa"]["crop_pad_px"]
    label_h = 19
    row_h = size + 2 * label_h
    sheet = Image.new("RGB", (2 * size * per_page, row_h * len(pages) + label_h), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((3, 1), f"RF A1   |   {layer}   |   v3 (left) and quality (right), same S1 coordinates",
              fill="black")
    pairs = []
    for row, f in enumerate(pages):
        page = [("folio", "=", f)]
        filters = page + [("method", "=", "RF")]
        boxes = {w["word_id"]: w["box_index"] for w in pq.read_table(
            source.path_of("words") / "words.parquet", columns=["box_index", "word_id"], filters=page).to_pylist()}
        runs = []
        for config in (source, cfg):
            units = pq.read_table(config.path_of("processed") / layer / "units.parquet", filters=filters).to_pylist()
            index = {(boxes[u["word_id"]], u["position"]): u for u in units}
            if len(index) != len(units):
                raise ValueError(f"{f}: duplicate RF position")
            runs.append(index)
        previous, current = runs
        if previous.keys() != current.keys():
            raise ValueError(f"{f}: RF positions differ between builds")
        pairs.extend((old, current[key]) for key, old in previous.items())
        changed = [key for key, old in previous.items() if old["label"] == "A1" and old["rle"] != current[key]["rle"]]
        y = label_h + row * row_h
        draw.line((0, y, sheet.width, y), fill="#aeb6c1")
        draw.text((3, y + 2), f"{f}   |   {len(changed)} changed masks, first {min(per_page, len(changed))} by box",
                  fill="black")
        image = load_s1(source, f)
        for col, key in enumerate(sorted(changed)[:per_page]):
            panel = pair_panel(image, previous[key], current[key], size, pad)
            x = col * panel.width
            sheet.paste(panel, (x, y + label_h))
            draw.text((x + 3, y + label_h + size), f"box {key[0]}   pos {key[1]}", fill="black")
    path = cfg.path_of("qa") / f"ring-cuts-{layer}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    report = fleck_counts(pairs, cfg["glyphs"]["baseline"]["min_component_px"])
    write_json(path.with_suffix(".json"), dict(layer=layer, folios=pages, source_config_hash=source.hash,
                                              config_hash=cfg.hash, **report))
    sheet.save(path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--layer", choices=["l5", "l10", "l10_reviewed"], default="l10_reviewed")
    parser.add_argument("--per-page", type=int, default=8)
    args = parser.parse_args()
    if args.per_page < 1:
        parser.error("--per-page must be positive")
    print(sheet(Config.load(args.config), args.layer, args.per_page))
