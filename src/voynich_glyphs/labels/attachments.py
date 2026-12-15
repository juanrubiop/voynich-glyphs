"""Reproduce L10's proposed recipient masks and show them on the registered S1 word."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml
from PIL import Image, ImageDraw

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.recover.attach import Box, Piece, crop_part, part_hash
from voynich_glyphs.recover.run import attach_all, recover_hash


def _parameters(root: Path, meta: dict, options: dict) -> dict:
    if "attachment_parameters" in meta:
        return meta["attachment_parameters"]
    # Older L10 runs recorded the config hash but didn't embed the parameters needed to replay a split.
    rc = yaml.safe_load((root / options["recover_config"]).read_text())
    old = {k: v for k, v in rc.items() if k != "attachment_review"}
    if meta["recover_config_hash"] not in (recover_hash(rc), recover_hash(old)):
        raise ValueError("Provide the original L10 recover config to reproduce the attachment masks")
    return rc["attach"]


def load_attachments(cfg: Config, lc: dict) -> list[dict]:
    """One query per candidate/word, including every recipient of a split.

    L10 records recipient IDs but not their individual masks. For splits, use L10's own
    allocator, including its line-band and small-part rules. A single recipient gets all pixels.
    """
    directory = cfg.path_of("processed") / lc.get("l10_dir", "l10")
    meta = json.loads((directory / "run.json").read_text())
    if meta["config_hash"] != cfg.hash:
        raise ValueError("L10 run and requested pipeline config differ")
    rows = pq.read_table(directory / "attachments.parquet",
                         filters=[("status", "in", ["attached", "split"])]).to_pylist()
    if not rows:
        return []
    proposals = {r["cand_id"]: r for r in rows}
    if len(proposals) != len(rows):
        raise ValueError("L10 attachment proposals have duplicate candidate IDs")
    if any((r["config_hash"], r["recover_config_hash"]) != (meta["config_hash"], meta["recover_config_hash"])
           for r in rows):
        raise ValueError("L10 attachment rows and run metadata differ")

    # The L10 run may point at a named L9 build; use precisely that input and select its proposed pieces.
    candidates = pq.read_table(cfg.root / meta["l9_dir"] / "candidates.parquet",
                               columns=["cand_id", "folio", "x0", "y0", "x1", "y1", "rle", "coverage_config_hash"],
                               filters=[("cand_id", "in", list(proposals))]).to_pylist()
    if len(candidates) != len(rows) or {c["cand_id"] for c in candidates} != set(proposals):
        raise ValueError("L9 is missing L10 candidates or has duplicate IDs")
    parts = defaultdict(list)
    split = []
    for c in candidates:
        prop = proposals[c["cand_id"]]
        if (c["folio"] != prop["folio"] or rle.area(c["rle"]) != prop["n_px"]
                or c["coverage_config_hash"] != meta["l9_coverage_config_hash"]):
            raise ValueError(f"L9 candidate {c['cand_id']} differs from the L10 source")
        mask = rle.decode(c["rle"], (c["y1"] - c["y0"], c["x1"] - c["x0"]))
        if prop["status"] == "attached":
            (wid,) = prop["word_ids"]
            parts[c["cand_id"]].append(crop_part(wid, c["cand_id"], c["x0"], c["y0"], mask))
        else:
            split.append(Piece(c["cand_id"], c["folio"], c["x0"], c["y0"], mask))
    if split:
        params = _parameters(cfg.root, meta, lc["attachments"])
        by_word, replay = attach_all(cfg, {"attach": params}, split)
        for r in replay:
            if r["word_ids"] != proposals[r["cand_id"]]["word_ids"]:
                raise ValueError(f"L10 split recipients changed for {r['cand_id']}")
        for assigned in by_word.values():
            for pt in assigned:
                parts[pt.cand_id].append(pt)

    recipients = {wid for r in rows for wid in r["word_ids"]}
    words = pq.read_table(cfg.path_of("words") / "words.parquet",
                          columns=["folio", "word_id", "box_x", "box_y", "box_w", "box_h", "x", "y", "w", "h"],
                          filters=[("word_id", "in", sorted(recipients))]).to_pylist()
    boxes = {(w["folio"], w["word_id"]): _display_box(w) for w in words}
    out = []
    for r in rows:
        for pt in parts[r["cand_id"]]:
            out.append({"folio": r["folio"], "cand_id": pt.cand_id, "word_id": pt.word_id,
                        "source_status": r["status"], "part_hash": part_hash(pt), "n_px": int(pt.mask.sum()),
                        "recover_config_hash": meta["recover_config_hash"],
                        "box": boxes[r["folio"], pt.word_id], "part": pt})
    return sorted(out, key=lambda a: (a["folio"], a["cand_id"], a["word_id"]))


def _display_box(word: dict) -> Box:
    """Some source boxes have zero width. Use the ink-snapped word extent when available."""
    prefix = "box_" if word["box_w"] > 0 and word["box_h"] > 0 else ""
    x, y, w, h = (word[prefix + dim] for dim in ("x", "y", "w", "h"))
    return Box(word["word_id"], x, y, x + w, y + h)


def attachment_crop(rgb: np.ndarray, row: dict, lc: dict) -> Image.Image:
    """Word and proposed ink in context. Blue corners mark the word; magenta tints the assigned pixels."""
    opts = lc["attachments"]
    b, pt = row["box"], row["part"]
    bx0, by0, bx1, by1 = math.floor(b.x0), math.floor(b.y0), math.ceil(b.x1), math.ceil(b.y1)
    h, w = pt.mask.shape
    pad = opts["pad_px"]
    x0 = max(0, min(bx0, pt.x0) - pad)
    y0 = max(0, min(by0, pt.y0) - pad)
    x1 = min(rgb.shape[1], max(bx1, pt.x0 + w) + pad)
    y1 = min(rgb.shape[0], max(by1, pt.y0 + h) + pad)
    img = rgb[y0:y1, x0:x1].copy()
    region = img[pt.y0-y0:pt.y0-y0+h, pt.x0-x0:pt.x0-x0+w]
    alpha = opts["tint_alpha"]
    region[pt.mask] = np.rint(region[pt.mask] * (1 - alpha) + np.array(opts["tint_rgb"]) * alpha)
    tile = Image.fromarray(img)
    draw = ImageDraw.Draw(tile)
    width = opts["box_width_px"]
    # Keep the long side's markers legible even if the other dimension collapsed in L2.
    arm_x = min(opts["box_corner_px"], (bx1 - bx0) // 2)
    arm_y = min(opts["box_corner_px"], (by1 - by0) // 2)
    for x, dx in ((bx0 - x0 - width, 1), (bx1 - x0 + width, -1)):
        for y, dy in ((by0 - y0 - width, 1), (by1 - y0 + width, -1)):
            draw.line([(x + dx * arm_x, y), (x, y), (x, y + dy * arm_y)],
                      fill=tuple(opts["box_rgb"]), width=width)
    return tile
