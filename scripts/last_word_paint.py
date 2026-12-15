"""Recover reviewed horizontal labels on painted ground with the existing L4 and L5 CC machinery."""

from __future__ import annotations

import argparse
import csv
import hashlib

import cv2
import numpy as np

from voynich_glyphs.config import Config
from voynich_glyphs.glyphs.baseline import components
from voynich_glyphs.glyphs.faint_box import _edges
from voynich_glyphs.glyphs.faint_filter import cut_fingerprint
from voynich_glyphs.glyphs.run import unit_record
from voynich_glyphs.glyphs.segment import build
from voynich_glyphs.images import load_s1
from voynich_glyphs.last_word_cuts import _schema, foreign_mask, input_rows, page_claims
from voynich_glyphs.schema import load_schema, write_parquet


def paint_components(rgb, claimed, body, p):
    """Select dark components crossing the body of the label. Ignore the continuous paint border."""
    channel = rgb[:, :, p["channel"]].astype(np.float32)
    smoothed = cv2.GaussianBlur(channel, (0, 0), p["smooth_sigma"])
    contrast = cv2.GaussianBlur(smoothed, (0, 0), p["background_sigma"]) - smoothed
    return [
        c
        for c in components(contrast > p["minimum_contrast"], p["min_component_px"])
        if c[body].any()
        and not (c & claimed).any()
        and not (c[0].any() or c[-1].any() or c[:, 0].any() or c[:, -1].any())
    ]


def extract(cfg, source, word, keys, trans, spec):
    p = cfg["last_words"]["painted_labels"]
    folio, wid = word["folio"], word["word_id"]
    rgb = load_s1(source, folio)
    x, y, w, h = (round(word["box_" + k]) for k in ("x", "y", "w", "h"))
    pad = p["context_px"]
    x0, y0 = max(x - pad, 0), max(y - pad, 0)
    x1, y1 = min(x + w + pad, rgb.shape[1]), min(y + h + pad, rgb.shape[0])
    claimed = foreign_mask(page_claims(source, folio), wid, (x0, y0, x1, y1))
    body = int(round(y + h * spec.get("body_fraction", p["body_fraction"]))) - y0
    masks = paint_components(rgb[y0:y1, x0:x1], claimed, body, p)
    if "min_height_fraction" in spec:
        masks = [m for m in masks if np.ptp(np.nonzero(m)[0]) + 1 >= h * spec["min_height_fraction"]]
    positions = spec.get("positions", list(range(len(masks))))
    if len(positions) != len(masks):
        raise ValueError(f"{wid}: unexpected number of painted-label components")
    units, paths = [], []
    variant = "S1_red_local_contrast_cc"
    threshold = p["minimum_contrast"]
    for pos, mask in zip(positions, masks, strict=True):
        edges = _edges(cfg, word, (x0, y0, mask), threshold, variant=variant)
        graph = build(wid, x0, y0, mask, edges)
        if graph is None:
            raise ValueError(f"{wid}: component lacks a pruned L4 edge")
        paths.extend(edges)
        for key in keys:
            rd, locus, idx = key
            if pos >= len(trans[key]) or ("positions" not in spec and len(trans[key]) != len(masks)):
                continue
            unit = unit_record(
                wid,
                folio,
                graph,
                rd,
                pos,
                mask,
                trans[key][pos],
                idx,
                None,
                graph.edge_ids,
                [],
                source="S1",
                threshold=threshold,
                version=cfg.layer_version("l5"),
                chash=cfg.hash,
            )
            unit.update(locus_id=locus, hypothesis_source=variant)
            units.append(unit)
    for rd, _, _ in keys:
        reading = [u for u in units if u["method"] == rd]
        if not reading:
            continue
        fingerprint = cut_fingerprint(reading)
        if fingerprint != spec["reviewed_fingerprint"]:
            raise ValueError(f"{wid}: changed painted-label partition {fingerprint}")
        for u in reading:
            u.update(
                cut_fingerprint=fingerprint,
                unit_id=hashlib.sha256(f"{fingerprint}|{rd}|{u['position']}".encode()).hexdigest()[:16],
            )
    return units, paths


def run(cfg):
    source = Config.load(cfg.root / cfg["last_words"]["source_config"])
    words, trans, links = input_rows(cfg, source)
    words_by_id = {w["word_id"]: w for page in words.values() for w in page}
    units, edges = [], []
    with (cfg.path_of("processed") / "placement/placements.csv").open(newline="") as fh:
        placements = list(csv.DictReader(fh))
    for spec in cfg["last_words"]["painted_labels"]["labels"]:
        wid = spec["word_id"]
        if spec.get("placement") == "supplemental":
            placed = [r for r in placements if r["word_id"] == wid]
            if not placed:
                raise ValueError(f"{wid}: missing reviewed placement")
            row = placed[0]
            x, y, x1, y1 = [int(row[k]) for k in ("x0", "y0", "x1", "y1")]
            word = dict(word_id=wid, folio=row["folio"], box_x=x, box_y=y, box_w=x1 - x, box_h=y1 - y)
            keys = [(r["reader"], r["locus_id"], int(r["word_index"])) for r in placed]
        else:
            word = words_by_id[wid]
            keys = [k for k, ids in links.items() if ids == {wid}]
        if len({k[0] for k in keys}) != len(keys):
            raise ValueError(f"{wid}: painted label requires a single linked token per reader")
        additions, paths = extract(cfg, source, word, keys, trans, spec)
        if not additions:
            raise ValueError(f"{wid}: reviewed components no longer align to any missing reader")
        units.extend(additions)
        edges.extend(paths)
    out = cfg.path_of("processed") / "paint"
    write_parquet(units, _schema(cfg), out / "units.parquet")
    write_parquet(edges, load_schema(cfg.path_of("schemas") / "faint_box_edges.v1.json")[0], out / "edges.parquet")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    run(Config.load(parser.parse_args().config))
