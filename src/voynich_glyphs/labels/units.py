"""L11 inputs and S1 crops for the glyph-reference task."""

from __future__ import annotations

import itertools
import math
import random
import re
from collections import defaultdict

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.images import checked_path
from voynich_glyphs.viewer.demo import sta_to_eva
from voynich_glyphs.wordink import grow_kernel


def agreed_positions(edges: pa.Table, readers: list[str], primary: str) -> pa.Table:
    """The same L6 positions must agree in geometry and full STA label across every pair."""
    if primary not in readers or len(readers) < 2:
        raise ValueError("The reference reader and comparison readers must be present in L5")
    edges = edges.filter(pc.field("geometry_agree") & pc.field("same_member")
                         & (pc.field("label_a") == pc.field("label_b")))
    matched = None
    for a, b in itertools.combinations(readers, 2):
        pair = edges.filter((pc.field("method_a") == a) & (pc.field("method_b") == b))
        pair = pair.select(["word_id", "label_a", "position_a", "position_b"])
        pair = pair.rename_columns(["word_id", "label", a, b])
        if matched is None:
            matched = pair
        else:
            keys = [name for name in pair.column_names if name in matched.column_names]
            matched = matched.join(pair, keys, join_type="inner", use_threads=False)
    return matched.select(["word_id", "label", primary]).rename_columns(["word_id", "label", "position"])


def select_examples(pool: list[dict], p: dict) -> tuple[list[dict], list[dict]]:
    """Representative reference masks, then a stratified random holdout from the unused masks.

    For references we prefer the class's typical width, height and area and low alignment
    cost. Ranking within each dimension gives each one the same weight independent of units.
    """
    if p["exemplars_per_class"] < 1 or p["plants_per_class"] < 1:
        raise ValueError("Select at least one exemplar and one planted query per class when available")
    groups = defaultdict(list)
    for row in pool:
        groups[row["label"]].append(row)
    references, plants = [], []
    rng = random.Random(p["seed"])
    for label in sorted(groups):
        rows = sorted(groups[label], key=lambda r: r["unit_id"])
        # Some classes occur only once. Show them, but reserve a plant wherever possible.
        nref = min(p["exemplars_per_class"], max(1, len(rows) - 1))
        dims = np.array([(r["x_max"] - r["x_min"], r["y_max"] - r["y_min"], r["area"])
                         for r in rows])
        deviations = abs(dims - np.median(dims, axis=0))
        ranks = np.zeros(len(rows), dtype=int)
        for values in [*deviations.T, np.array([r["cost"] for r in rows])]:
            ranks += np.searchsorted(np.sort(values), values)
        ranked = [rows[i] for i in np.argsort(ranks, kind="stable")]
        chosen, pages = [], set()
        for row in ranked:
            if row["folio"] not in pages:
                chosen.append(row)
                pages.add(row["folio"])
            if len(chosen) == nref:
                break
        chosen_ids = {row["unit_id"] for row in chosen}
        chosen.extend([r for r in ranked if r["unit_id"] not in chosen_ids][:nref - len(chosen)])
        references.extend(chosen)
        chosen_ids.update(r["unit_id"] for r in chosen)
        available = [r for r in rows if r["unit_id"] not in chosen_ids]
        plants.extend(rng.sample(available, min(len(available), p["plants_per_class"])))
    return references, plants


def load_free_units(cfg: Config, lc: dict, directory: str) -> list[dict]:
    path = cfg.path_of("processed") / directory / "free_units.parquet"
    free = pq.read_table(path, filters=[("method", "=", lc["units"]["method"])]).to_pylist()
    if any(row["config_hash"] != cfg.hash for row in free):
        raise ValueError(f"{path}: free units were built with a different pipeline config")
    for row in free:
        row.update(origin="free", label=None, eva=None, word_id=None)
    return sorted(free, key=lambda r: (r["folio"], r["cand_id"], r["position"]))


def prepare_units(cfg: Config, lc: dict) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Return free queries, held-out labelled queries, reference rows, and STA-to-EVA classes."""
    p = lc["units"]
    gc = cfg["glyphs"]
    if gc["units"] != "sta" or gc["source"] != "S1":
        raise ValueError("L11 references require L5 STA labels on S1")
    edges = pq.read_table(cfg.path_of("agreement") / "positions.parquet",
                          columns=["word_id", "position_a", "position_b", "method_a", "method_b",
                                   "label_a", "label_b", "geometry_agree", "same_member"],
                          filters=[("same_member", "=", True), ("config_hash", "=", cfg.hash)])
    keys = agreed_positions(edges, gc["readers"], p["reader"])
    path = cfg.path_of("glyphs") / "units.parquet"
    meta = pq.read_table(path, columns=["word_id", "position", "label", "unit_id", "folio", "cost", "area",
                                        "x_min", "x_max", "y_min", "y_max"],
                         filters=[("method", "=", p["reader"]), ("area", ">", 0),
                                  ("source", "=", gc["source"]), ("threshold", "=", gc["threshold"]),
                                  ("config_hash", "=", cfg.hash)])
    pool = meta.join(keys, ["word_id", "position", "label"], join_type="inner", use_threads=False).to_pylist()
    tc = cfg["transcription_tables"]
    code = re.compile(tc["sta_glyph_regex"])
    pool = [r for r in pool if code.fullmatch(r["label"]) and r["label"][0] != tc["unreadable_sta_family"]]
    if not pool:
        raise ValueError("No matching L5 and L6 glyphs with readable STA codes for this pipeline hash")
    refs, plants = select_examples(pool, p)
    checked_path(cfg, tc["rules_archive"])
    eva = sta_to_eva(cfg)
    classes = {r["label"]: eva.get(r["label"]) for r in refs}

    # Read the large RLE column only for the selected rows.
    ids = [row["unit_id"] for row in refs + plants]
    shapes = pq.read_table(path, filters=[("unit_id", "in", ids)],
                           columns=["unit_id", "rle", "region_x0", "region_y0", "region_w", "region_h",
                                    "method", "layer_version", "config_hash"]).to_pylist()
    by_id = {r["unit_id"]: r for r in shapes}
    for group, origin in [(refs, "reference"), (plants, "planted")]:
        for row in group:
            row.update(by_id[row["unit_id"]], origin=origin, eva=classes[row["label"]], cand_id=None)
    free = load_free_units(cfg, lc, lc.get("l10_dir", "l10"))
    return free, plants, refs, classes


def unit_crop(row: dict, rgb: np.ndarray, lc: dict) -> Image.Image:
    """Crop S1 pixels and either isolate a reference or outline a query's own mask."""
    p = lc["units"]
    reference = row["origin"] == "reference"
    pad = p["reference_pad_px"] if reference else p["query_pad_px"]
    size = p["reference_tile_px"] if reference else p["query_tile_px"]
    x0 = max(0, int(row["x_min"]) - pad)
    y0 = max(0, int(row["y_min"]) - pad)
    x1 = min(rgb.shape[1], int(row["x_max"]) + pad)
    y1 = min(rgb.shape[0], int(row["y_max"]) + pad)
    image = rgb[y0:y1, x0:x1].copy()
    rx, ry = row["region_x0"], row["region_y0"]
    mw, mh = row["region_w"], row["region_h"]
    m = rle.decode(row["rle"], (mh, mw))
    # Crops can extend outside an L10 component's tight mask, or truncate an L5 word region.
    ax, ay = max(rx, x0), max(ry, y0)
    bx, by = min(rx + mw, x1), min(ry + mh, y1)
    mask = np.zeros(image.shape[:2], np.uint8)
    mask[ay-y0:by-y0, ax-x0:bx-x0] = m[ay-ry:by-ry, ax-rx:bx-rx]
    if not mask.any():
        raise ValueError(f"{row['unit_id']}: unit mask outside S1 crop")
    if reference:
        image[mask == 0] = 255
    else:
        gap = p["outline_gap_px"]
        inner = cv2.dilate(mask, grow_kernel(gap))
        outer = cv2.dilate(mask, grow_kernel(gap + p["outline_width_px"]))
        image[outer > inner] = p["outline_rgb"]
    crop = Image.fromarray(image)
    scale = size / max(crop.size)
    crop = crop.resize(tuple(max(1, round(d * scale)) for d in crop.size), Image.Resampling.LANCZOS)
    tile = Image.new("RGB", (size, size), "white")
    tile.paste(crop, ((size - crop.width) // 2, (size - crop.height) // 2))
    return tile


def reference_sheet(refs: list[dict], crops: dict[str, Image.Image], lc: dict) -> Image.Image:
    """Per-class exemplars labelled with L5 STA codes and their bitrans EVA equivalents."""
    p = lc["units"]
    groups = defaultdict(list)
    for r in refs:
        groups[r["label"]].append(r)
    tile, label_px = p["reference_tile_px"], p["reference_label_px"]
    cell_w = tile * p["exemplars_per_class"] + label_px
    cell_h = tile + 2 * label_px
    cols = min(len(groups), p["reference_columns"])
    sheet = Image.new("RGB", (cell_w * cols, cell_h * math.ceil(len(groups) / cols)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=label_px)
    for i, (name, rows) in enumerate(sorted(groups.items())):
        x, y = (i % cols) * cell_w, (i // cols) * cell_h
        eva = rows[0]["eva"]
        draw.text((x, y), f"{name}  {eva if eva is not None else '–'}", font=font, fill="black")
        for j, r in enumerate(rows):
            sheet.paste(crops[r["unit_id"]], (x + j * tile, y + label_px + label_px // 2))
    return sheet
