"""Recover visually located glyph positions from displaced paragraph-word boxes."""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image, ImageDraw

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.glyphs.faint_box import _edges, _page_map
from voynich_glyphs.glyphs.faint_filter import cut_fingerprint
from voynich_glyphs.glyphs.run import unit_record
from voynich_glyphs.glyphs.segment import build
from voynich_glyphs.images import checked_path, s1_key
from voynich_glyphs.last_word_cuts import _bounds, _schema, foreign_mask, input_rows, page_claims
from voynich_glyphs.schema import load_schema, write_parquet


def component_digests(binary, origin, word_id, position, min_size):
    """Fingerprint native connected components, excluding any clipped by the search window."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8))
    x0, y0 = origin
    result = {}
    for idx in range(1, n):
        x, y, w, h, area = map(int, stats[idx])
        if area < min_size or min(x, y) == 0 or x + w == binary.shape[1] or y + h == binary.shape[0]:
            continue
        mask = labels[y : y + h, x : x + w] == idx
        unit = dict(
            word_id=word_id,
            position=position,
            region_x0=x0 + x,
            region_y0=y0 + y,
            region_w=w,
            region_h=h,
            rle=rle.encode(mask),
        )
        result[cut_fingerprint([unit])] = idx
    return labels, result


def search_window(word, shape, margin_heights):
    x, y, w, h = (word["box_" + k] for k in ("x", "y", "w", "h"))
    pad = h * margin_heights
    return _bounds((x - pad, y - pad, x + w + pad, y + h + pad), shape)


def make_sheet(page, cases, p, path):
    width, height = p["sheet_width"], p["sheet_height"]
    sheet = Image.new("RGB", (3 * width, (height + 32) * len(cases)), "white")
    for idx, (word, spec, bounds, other, kept) in enumerate(cases):
        x, y = bounds[:2]
        raw = page.crop(bounds).convert("RGB")
        annotated = raw.copy()
        for mask, color in [(other, "#b90cdf"), (kept, "#05eac0")]:
            annotated.paste(
                Image.blend(annotated, Image.new("RGB", raw.size, color), 0.65), mask=Image.fromarray(mask)
            )
        bx, by, bw, bh = (word["box_" + k] for k in ("x", "y", "w", "h"))
        ImageDraw.Draw(annotated).rectangle((bx - x, by - y, bx + bw - x, by + bh - y), outline="#008bc4", width=2)
        close = raw.copy()
        close.paste(Image.blend(raw, Image.new("RGB", raw.size, "#05eac0"), 0.65), mask=Image.fromarray(kept))
        ys, xs = np.nonzero(kept)
        pad = max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)
        close = close.crop(
            (
                max(0, xs.min() - pad),
                max(0, ys.min() - pad),
                min(raw.width, xs.max() + pad + 1),
                min(raw.height, ys.max() + pad + 1),
            )
        )
        top = idx * (height + 32)
        tag = f"{word['folio']} / box {word['box_index']} / {word['zl_locus_id']} / glyph position {spec['position']}"
        pen = ImageDraw.Draw(sheet)
        pen.text((4, top), tag, fill="black")
        pen.text(
            (width + 4, top), "Blue = baseline box | Purple = foreign mask | Green = added glyph", fill="black"
        )
        pen.text((2 * width + 4, top), "Added glyph on S1  /  reading " + " ".join(word["zl_words"]), fill="black")
        for j, panel in enumerate([raw, annotated, close]):
            ratio = min(width / panel.width, height / panel.height)
            panel = panel.resize(
                (round(panel.width * ratio), round(panel.height * ratio)), Image.Resampling.LANCZOS
            )
            sheet.paste(panel, (j * width + (width - panel.width) // 2, top + 22 + (height - panel.height) // 2))
    sheet.save(path)


def run(cfg):
    src = Config.load(cfg.root / cfg["last_words"]["source_config"])
    p = cfg["last_word_located"]
    by_page, trans, links = input_rows(cfg, src)
    words = {w["word_id"]: w for page in by_page.values() for w in page}
    by_folio = defaultdict(list)
    for spec in p["words"]:
        word = words[spec["word_id"]]
        by_folio[word["folio"]].append((word, spec))
    units, paths = [], []
    dest = cfg.path_of("processed") / "located"
    (dest / "qa").mkdir(exist_ok=True, parents=True)
    for folio, targets in by_folio.items():
        prob = _page_map(src.path_of("ink"), folio)
        claims = page_claims(src, folio)
        cases = []
        for word, spec in targets:
            wid, pos, threshold = word["word_id"], spec["position"], spec["threshold"]
            bounds = search_window(word, prob.shape, p["search_margin_heights"])
            x, y, right, bottom = bounds
            labels, digest = component_digests(
                prob[y:bottom, x:right] >= threshold, (x, y), wid, pos, p["min_component_px"]
            )
            mask = np.isin(labels, [digest[k] for k in spec["components"]])
            other = foreign_mask(claims, wid, bounds)
            mask &= ~other
            variant = "S1_located_paragraph_component"
            edges = _edges(cfg, word, (x, y, mask), threshold, variant=variant)
            graph = build(wid, x, y, mask, edges)
            if graph is None:
                raise ValueError(f"{wid}: reviewed component lacks an L4 path")
            keys = [k for k, ids in links.items() if ids == {wid}]
            if not keys or len(keys) != len({k[0] for k in keys}):
                raise ValueError(f"{wid}: expected one missing word per participating reader")
            for key in keys:
                rd, locus, word_index = key
                u = unit_record(
                    wid,
                    folio,
                    graph,
                    rd,
                    pos,
                    mask,
                    trans[key][pos],
                    word_index,
                    None,
                    graph.edge_ids,
                    [],
                    source="S1",
                    threshold=threshold,
                    version=cfg.layer_version("l5"),
                    chash=cfg.hash,
                )
                fp = cut_fingerprint([u])
                if fp != spec["reviewed_fingerprint"]:
                    raise ValueError(f"{wid}: changed reviewed glyph mask {fp}")
                u.update(
                    locus_id=locus,
                    hypothesis_source=variant,
                    cut_fingerprint=fp,
                    unit_id=hashlib.sha256(f"{fp}|{rd}|{pos}".encode()).hexdigest()[:16],
                )
                units.append(u)
            paths.extend(edges)
            cases.append((word, spec, bounds, other, mask))
        with Image.open(checked_path(src, s1_key(src, folio))) as page:
            make_sheet(page, cases, p, dest / "qa" / f"{folio}.png")
    write_parquet(units, _schema(cfg), dest / "units.parquet")
    write_parquet(
        paths, load_schema(cfg.path_of("schemas") / "faint_box_edges.v1.json")[0], dest / "edges.parquet"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    run(Config.load(parser.parse_args().config))
