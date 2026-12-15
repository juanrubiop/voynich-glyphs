"""L4: stroke graphs per word, source, threshold and pruning state, with edge persistence."""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from multiprocessing import get_context

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.schema import TableWriter, load_schema, to_table
from voynich_glyphs.ink.run import load_map
from voynich_glyphs.rings import PageLayout, rings
from voynich_glyphs.wordink import grow_kernel, line_bands, own_masks, own_region, ring_bands
from voynich_glyphs.strokes.graph import (
    extract, geometry, merge_degree2, persistence, prune, skeleton, stroke_distance, strokes,
)

log = logging.getLogger(__name__)
LAYER = "l4"


def _id(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16]


def _range(surv: list[bool], sweep: list[float], t: float) -> tuple[float | None, float | None, int]:
    """Contiguous run of surviving sweep thresholds around the sweep value nearest to ``t``."""
    i = int(np.argmin([abs(s - t) for s in sweep]))
    if not surv[i]:
        return None, None, int(sum(surv))
    lo = hi = i
    while lo > 0 and surv[lo - 1]:
        lo -= 1
    while hi < len(sweep) - 1 and surv[hi + 1]:
        hi += 1
    return float(sweep[lo]), float(sweep[hi]), int(sum(surv))


def page_bands(cfg: Config, folio: str, words: list[dict], masks: list[dict]) -> dict:
    """Text bands from S1 masks at the band threshold, applied to all graph sources."""
    b = cfg["strokes"]["band"]
    l3 = {r["word_id"]: r for r in masks if r["source"] == "S1" and r["threshold"] == b["threshold"]}
    masks_by_word = own_masks(words, l3, cfg["strokes"]["word_polygon_grow_px"], rle.decode)
    bands = line_bands(words, masks_by_word, b)
    layout = PageLayout.from_config(cfg, folio)
    if layout.circular_band:
        circles, _ = rings(words, layout.axis["min_ring_words"])
        bands.update(ring_bands(words, masks_by_word, circles, b))
    return bands


def page_rows(cfg_path: str, folio: str) -> dict[str, list[dict]]:
    cfg = Config.load(cfg_path)
    sc = cfg["strokes"]
    version, chash = cfg.layer_version(LAYER), cfg.hash
    idir = cfg.path_of("ink")
    maps = {r["source"]: r for r in pq.read_table(idir / "maps.parquet").to_pylist() if r["folio"] == folio}
    s1_like = [s for s in sc["s1_sources"] if s in maps]
    sources = s1_like + [s for s in sc["s2_sources"] if s in maps]
    masks = [r for r in pq.read_table(idir / "masks.parquet", filters=[("folio", "=", folio)]).to_pylist()
             if r["source"] in sources]
    by = defaultdict(dict)
    for r in masks:
        by[(r["word_id"], r["source"])][r["threshold"]] = r
    prob_maps = {s: load_map(idir / maps[s]["path"]) for s in sources}
    polys = {r["word_id"]: r for r in pq.read_table(cfg.path_of("words") / "words.parquet",
                                                    filters=[("folio", "=", folio)]).to_pylist()}
    kern = grow_kernel(sc["word_polygon_grow_px"])
    bands = page_bands(cfg, folio, list(polys.values()), masks)
    out = {"graphs": [], "nodes": [], "edges": [], "strokes": []}
    sweep = [float(t) for t in sc["persistence"]["sweep"]]
    for (wid, source), per_t in by.items():
        thresholds = sc["s1_thresholds"] if source in s1_like else sc["s2_thresholds"]
        any_r = next(iter(per_t.values()))
        x0, y0, w, h = any_r["x0"], any_r["y0"], any_r["w"], any_r["h"]
        own = own_region(polys[wid], x0, y0, w, h, kern)
        band = bands.get(wid)
        prob = prob_maps[source][y0:y0 + h, x0:x0 + w] * own  # 0 wherever the source is not valid
        if band is not None:  # drop components of neighbouring lines (judged on this source's mask)
            prob = prob * band.keep_components(prob >= min(sweep), x0, y0)
        sweep_sk = [skeleton(prob >= s) for s in sweep]
        for t in thresholds:
            r = per_t.get(float(t))
            if r is None:
                continue
            mask = rle.decode(r["rle"], (h, w)) & own
            if band is not None:
                mask &= band.keep_components(mask, x0, y0)
            dist = stroke_distance(mask)
            sk = skeleton(mask)
            g_raw = merge_degree2(extract(sk))
            variants = [(False, g_raw)]
            p = sc["prune"]
            variants.append((True, merge_degree2(extract(prune(sk, g_raw, p["spur_px"], p["min_isolated_px"])))))
            for pruned, g in variants:
                gkey = {"word_id": wid, "folio": folio, "source": source, "threshold": float(t), "pruned": pruned}
                geo = {e.idx: geometry(e, x0, y0, dist, prob, sc["smooth_px"], sc["tangent_px"]) for e in g.edges}
                surv = persistence([np.array(e.path) for e in g.edges], sweep_sk, sc["persistence"]["tol_px"],
                                   sc["persistence"]["min_fraction"])
                node_ids = []
                for n in g.nodes:
                    r_, c_ = n.rc
                    nid = _id(wid, source, t, pruned, "n", round(r_, 1), round(c_, 1), version)
                    node_ids.append(nid)
                    out["nodes"].append({**gkey, "node_id": nid, "x": c_ + x0 + 0.5, "y": r_ + y0 + 0.5,
                                         "kind": n.kind, "degree": g.degree(n.idx), "n_pixels": len(n.pixels),
                                         "layer_version": version, "config_hash": chash})
                edge_ids = []
                for e, s_ in zip(g.edges, surv):
                    gg = geo[e.idx]
                    eid = _id(wid, source, t, pruned, "e", e.path[0], e.path[-1], len(e.path), version)
                    edge_ids.append(eid)
                    lo, hi, ns = _range(s_, sweep, float(t))
                    out["edges"].append({
                        **gkey, "edge_id": eid, "node_a": node_ids[e.a], "node_b": node_ids[e.b],
                        "path_x": gg.path_xy[:, 0].tolist(), "path_y": gg.path_xy[:, 1].tolist(),
                        "center_x": gg.center[:, 0].tolist(), "center_y": gg.center[:, 1].tolist(),
                        "width": gg.width.tolist(), "intensity": gg.intensity.astype(float).tolist(),
                        "length": gg.length, "mean_curvature": gg.mean_curv, "max_curvature": gg.max_curv,
                        "direction": gg.direction, "direction_var": gg.direction_var,
                        "persist_lo": lo, "persist_hi": hi, "persist_n": ns,
                        "layer_version": version, "config_hash": chash})
                sts = strokes(g, geo, sc["min_continuity"])
                for st in sts:
                    ids = [edge_ids[i] for i in st.edges]
                    out["strokes"].append({**gkey, "stroke_id": _id(*ids, st.kind, version), "edge_ids": ids,
                                           "link_scores": st.links, "score": st.score, "kind": st.kind,
                                           "length": float(sum(geo[i].length for i in st.edges)),
                                           "layer_version": version, "config_hash": chash})
                out["graphs"].append({**gkey, "x0": x0, "y0": y0, "w": w, "h": h, "mask_px": int(mask.sum()),
                                      "skeleton_px": int(sk.sum()), "n_nodes": len(g.nodes), "n_edges": len(g.edges),
                                      "n_strokes": sum(s.kind == "primary" for s in sts),
                                      "n_alternatives": sum(s.kind == "alternative" for s in sts),
                                      "layer_version": version, "config_hash": chash})
    return out


def run(cfg: Config) -> dict[str, int]:
    """Writes one table per output into the L4 folder, one row group per page, as pages finish (in page order),
    so memory stays near one page per worker; returns the row count of each table."""
    folios = sorted({r["folio"] for r in pq.read_table(cfg.path_of("ink") / "masks.parquet",
                                                         columns=["folio"]).to_pylist()},
                    key=[p["folio"] for p in cfg["pilot"]].index)
    names = ("graphs", "nodes", "edges", "strokes")
    schemas = {k: load_schema(cfg.path_of("schemas") / f"l4_{k}.v1.json")[0] for k in names}
    out = cfg.path_of("strokes")
    workers = cfg["strokes"]["workers"]
    with ExitStack() as stack:
        writers = {k: stack.enter_context(TableWriter(out / f"{k}.parquet", schemas[k])) for k in names}
        context = get_context(cfg["strokes"].get("start_method"))
        ex = stack.enter_context(ProcessPoolExecutor(max_workers=workers, mp_context=context))
        pending: deque = deque()
        todo = iter(folios)
        for folio in todo:
            pending.append((folio, ex.submit(page_rows, str(cfg.path), folio)))
            if len(pending) < workers:
                continue
            _write_page(*pending.popleft(), writers, schemas)
        while pending:
            _write_page(*pending.popleft(), writers, schemas)
        return {k: w.rows for k, w in writers.items()}


def _write_page(folio, fut, writers, schemas) -> None:
    rows = fut.result()
    log.info("%s: %d graphs, %d edges, %d strokes", folio, len(rows["graphs"]), len(rows["edges"]),
             len(rows["strokes"]))
    for k, w in writers.items():
        w.write(to_table(rows[k], schemas[k]))
