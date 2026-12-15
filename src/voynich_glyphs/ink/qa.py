"""QA for L3: page thumbnails, a per-source contact strip, and a Markdown report of proxies."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.images import load_s1
from voynich_glyphs.ink.run import load_map


def thumbnails(cfg: Config, maps: list[dict]) -> None:
    q = cfg["ink"]["qa"]
    qdir = cfg.path_of("qa") / "ink"
    qdir.mkdir(parents=True, exist_ok=True)
    by = defaultdict(list)
    for m in maps:
        by[m["folio"]].append(m)
    for folio, ms in by.items():
        s1 = next(m for m in ms if m["kind"] in ("s1", "s1_pooled_model"))
        prob = load_map(cfg.path_of("ink") / s1["path"])
        k = q["thumb_scale"]
        th = cv2.resize((255 * (1 - prob)).astype(np.uint8), None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(qdir / f"{folio}_S1.jpg"), th, [cv2.IMWRITE_JPEG_QUALITY, q["jpeg_quality"]])
        if len(ms) > 1:  # strip of one text crop across sources
            words = [r for r in pq.read_table(cfg.path_of("words") / "words.parquet").to_pylist() if r["folio"] == folio]
            cx = int(np.median([w["x"] for w in words]))
            cy = int(np.median([w["y"] for w in words]))
            hw, hh = q["strip_crop_px"]
            x0, y0 = max(cx - hw // 2, 0), max(cy - hh // 2, 0)
            rgb = cv2.cvtColor(load_s1(cfg, folio), cv2.COLOR_RGB2BGR)[y0:y0 + hh, x0:x0 + hw]
            tiles = [rgb]
            for m in ms:
                p = load_map(cfg.path_of("ink") / m["path"])[y0:y0 + hh, x0:x0 + hw]
                t = cv2.cvtColor((255 * (1 - p)).astype(np.uint8), cv2.COLOR_GRAY2BGR)
                cv2.putText(t, m["source"], (5, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                tiles.append(t)
            cols = q["strip_columns"]
            while len(tiles) % cols:
                tiles.append(np.full_like(tiles[0], 255))
            grid = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
            cv2.imwrite(str(qdir / f"{folio}_sources.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, q["jpeg_quality"]])


def report(cfg: Config) -> Path:
    d = cfg.path_of("ink")
    maps = pq.read_table(d / "maps.parquet").to_pylist()
    masks = pq.read_table(d / "masks.parquet").to_pylist()
    ref_t = cfg["ink"]["qa"]["compare_threshold"]
    out: list[str] = []
    w = out.append
    w("# L3 ink: QA report")
    w("")
    w(f"Config hash `{cfg.hash}`. Maps: ink score = density (darkness scaled from the parchment mean to the "
      "ink mean) x colour gate (colour sources); see l3_maps.model_json. Figures are proxies, not accuracy. "
      "Thumbnails: `qa/ink/<folio>_S1.jpg`; one text crop across all sources: `qa/ink/<folio>_sources.jpg`.")
    w("")
    w("## Maps")
    w("")
    w("| folio | sources | S1 ink darkness (density 1) | S1 parchment darkness (density 0) | mean S1 ink share in "
      f"word regions (score >= {ref_t}) |")
    w("|---|---|---|---|---|")
    by = defaultdict(list)
    for m in maps:
        by[m["folio"]].append(m)
    shares = defaultdict(lambda: defaultdict(list))
    for r in masks:
        if r["source"] == "S1" and r["threshold"] == ref_t:
            shares[r["source"]][r["folio"]].append(r["area"] / max(r["w"] * r["h"], 1))
    for folio, ms in by.items():
        s1 = next(m for m in ms if m["kind"] in ("s1", "s1_pooled_model"))
        mj = json.loads(s1["model_json"])
        a = np.mean(shares["S1"][folio]) if shares["S1"][folio] else float("nan")
        w(f"| {folio} | {len(ms)} | {mj['density_hi']:.3f} | {mj['density_lo']:.3f} | {a:.3f} |")
    w("")
    w(f"## S1 against S2 at threshold {ref_t} (word regions)")
    w("")
    w("Intersection over union of the S1 mask and each S2 source's mask, and the share of each mask's pixels "
      "missing from the other (S2-only ink is detail S1 may have lost; S1-only ink may be noise or ink that "
      "the band does not show).")
    w("")
    key = {(r["word_id"], r["source"]): r for r in masks if r["threshold"] == ref_t}
    stats = defaultdict(lambda: [0, 0, 0, 0])  # inter, union, s1_only, s2_only
    for (wid, src), r in key.items():
        if src == "S1":
            continue
        s1 = key.get((wid, "S1"))
        if s1 is None or r["coverage"] < cfg["ink"]["qa"]["min_coverage"]:
            continue
        a = rle.decode(s1["rle"], (s1["h"], s1["w"]))
        b = rle.decode(r["rle"], (r["h"], r["w"]))
        st = stats[src]
        st[0] += int((a & b).sum())
        st[1] += int((a | b).sum())
        st[2] += int((a & ~b).sum())
        st[3] += int((b & ~a).sum())
    w("| source | IoU with S1 | S1-only share of S1 ink | S2-only share of S2 ink |")
    w("|---|---|---|---|")
    for src, (i, u, a_only, b_only) in sorted(stats.items()):
        w(f"| {src} | {i / max(u, 1):.3f} | {a_only / max(i + a_only, 1):.3f} | {b_only / max(i + b_only, 1):.3f} |")
    path = cfg.path_of("qa") / "ink" / "report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path
