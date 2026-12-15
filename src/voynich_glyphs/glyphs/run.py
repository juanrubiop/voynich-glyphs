"""L5: glyph hypotheses per word from each reader (STA glyph sequences aligned to the stroke graph) and from
an unsupervised baseline."""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from dataclasses import dataclass
from functools import partial

import numpy as np
import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.glyphs import axis as reading, baseline
from voynich_glyphs.glyphs.segment import (
    Model, WordGraph, align, build, seg_extent, seg_mask, seg_raster,
)
from voynich_glyphs.rings import PageLayout
from voynich_glyphs.strokes.run import page_bands
from voynich_glyphs.wordink import grow_kernel, own_region

log = logging.getLogger(__name__)
LAYER = "l5"


def _id(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16]


@dataclass
class WordTask:
    word: dict                       # L2 row (for a merge task: the first member's row)
    graphs: list[WordGraph]          # one per candidate reading direction
    sequences: dict[str, tuple[list[str], list[int], str]]  # reader -> (labels, reader word index per label, kind)
    # Merge task: several L2 boxes that share one reader word (IT splits a word the reader reads as one). They
    # are segmented together with the reader's whole glyph sequence; each unit then goes to the box holding
    # most of its ink. members: (word_id, mask of that box's ink in the task region).
    members: list[tuple[str, np.ndarray]] | None = None

    @property
    def graph(self) -> WordGraph:
        return self.graphs[0]


def load_tasks(cfg: Config, augment=None) -> list[WordTask]:
    """One task per word with ink (and per merge group). ``augment(word, x0, y0, mask)`` may return
    ``(x0, y0, mask, edge_rows)`` to replace a word's own ink and its pruned edges (L10: ink recovered by the
    coverage layer), or None to keep them."""
    gc = cfg["glyphs"]
    src, thr = gc["source"], float(gc["threshold"])
    words = pq.read_table(cfg.path_of("words") / "words.parquet").to_pylist()
    trans = {(r["reader"], r["locus_id"], r["word_index"]): r for r in
             pq.read_table(cfg.path_of("transcriptions") / "words.parquet",
                           columns=["reader", "locus_id", "word_index", "sta_glyphs", "eva_first"]).to_pylist()}
    masks = {r["word_id"]: r for r in pq.read_table(cfg.path_of("ink") / "masks.parquet",
                                                    filters=[("source", "=", src), ("threshold", "=", thr)]
                                                    ).to_pylist()}
    edges = defaultdict(list)
    for e in pq.read_table(cfg.path_of("strokes") / "edges.parquet",
                           columns=["word_id", "source", "threshold", "pruned", "edge_id", "path_x", "path_y",
                                    "node_a", "node_b"],
                           filters=[("source", "=", src), ("threshold", "=", thr), ("pruned", "=", True)]
                           ).to_pylist():
        edges[e["word_id"]].append(e)
    mask_rows = masks.values()
    bp = cfg["strokes"]["band"]
    folios = {w["folio"] for w in words}
    if (src != "S1" or thr != bp["threshold"]) and any(PageLayout.from_config(cfg, f).circular_band for f in folios):
        # L4 estimates each band once from the reference mask, then applies it to every source and threshold.
        mask_rows = pq.read_table(cfg.path_of("ink") / "masks.parquet",
                                  filters=[("source", "=", "S1"), ("threshold", "=", bp["threshold"])]
                                  ).to_pylist()
    return prepare_tasks(cfg, words, trans, masks, edges, mask_rows, augment=augment)


def prepare_tasks(cfg, words, trans, masks, edges, mask_rows, *, augment=None, word_ids=None):
    """Build reader tasks using full-page geometry, optionally for only the requested boxes.

    All words and reference masks on each page participate in band and layout fitting.
    Only the requested boxes contribute word graphs or merge members.
    """
    gc = cfg["glyphs"]
    kern = grow_kernel(cfg["strokes"]["word_polygon_grow_px"])
    words_by_page = defaultdict(list)
    for w in words:
        words_by_page[w["folio"]].append(w)
    layouts = {f: PageLayout.from_config(cfg, f) for f in words_by_page}
    masks_by_page = defaultdict(list)
    for r in mask_rows:
        masks_by_page[r["folio"]].append(r)
    bands, circ, centres, inward, upright, arcs = {}, {}, {}, {}, {}, {}
    horizontal_labels = set()
    for folio, ws in words_by_page.items():
        axis = layouts[folio].axis
        bands.update(page_bands(cfg, folio, ws, masks_by_page[folio]))
        circles, cs = reading.rings(ws, axis["min_ring_words"])
        circ.update(circles)
        centres.update(cs)
        inward.update(reading.inward_label_centres(circles, axis.get("inward_labels", {})))
        upright.update(reading.upright_axes({folio: axis.get("upright_blocks", {}).get(folio, [])}))
        arcs.update(reading.arc_loci(ws, axis.get("arc_loci")))
        horizontal_labels.update(reading.horizontal_label_fields(ws, axis.get("horizontal_labels")))

    def graphs_for(w, x0, y0, mask, edge_rows, band):
        layout = layouts[w["folio"]]
        reads = reading.candidates(w, mask, x0, y0, circ, centres, layout.axis, getattr(band, "b", None),
                                   arcs.get((w["folio"], w["line_id"])),
                                   (w["folio"], w["locus_type"]) in horizontal_labels,
                                   inward_centre=inward.get((w["folio"], w["line_id"])),
                                   upright_axis=upright.get((w["folio"], w["line_id"])))
        gs = []
        for rd in reads:
            g = build(w["word_id"], x0, y0, mask, edge_rows, rd.tangent, rd.proj)
            if g is not None:
                g.mode = rd.mode
                g.reading_frame_model = layout.reading_frame_model and rd.mode not in ("line", "x")
                gs.append(g)
        return gs

    def sequence(w, rd):
        k = rd.lower()
        labels, widx = [], []
        for i in w[f"{k}_word_indices"]:
            t = trans.get((rd, w[f"{k}_locus_id"], i))
            if t is None:
                continue
            units = t["sta_glyphs"] if gc["units"] == "sta" else list(t["eva_first"])
            labels += units
            widx += [i] * len(units)
        return labels, widx

    tasks, prep = [], {}
    for w in words:
        if word_ids is not None and w["word_id"] not in word_ids:
            continue
        m = masks.get(w["word_id"])
        if m is None:
            continue
        own = own_region(w, m["x0"], m["y0"], m["w"], m["h"], kern)
        mask = rle.decode(m["rle"], (m["h"], m["w"])) & own
        band = bands.get(w["word_id"])
        if band is not None:
            mask &= band.keep_components(mask, m["x0"], m["y0"])
        x0, y0 = m["x0"], m["y0"]
        if augment is not None:
            aug = augment(w, x0, y0, mask)
            if aug is not None:
                x0, y0, mask, edges[w["word_id"]] = aug
        prep[w["word_id"]] = (w, x0, y0, mask, band)
        gs = graphs_for(w, x0, y0, mask, edges.get(w["word_id"], []), band)
        if not gs:
            continue
        seqs = {}
        for rd in gc["readers"]:
            kind = w[f"{rd.lower()}_alignment"]
            if kind not in gc["aligned_kinds"]:
                continue
            labels, widx = sequence(w, rd)
            if labels:
                seqs[rd] = (labels, widx, kind)
        tasks.append(WordTask(w, gs, seqs))

    if gc["segment_merges"]:
        groups = defaultdict(list)
        for w in words:
            for rd in gc["readers"]:
                k = rd.lower()
                if w[f"{k}_alignment"] == "merge" and w["word_id"] in prep and w[f"{k}_word_indices"]:
                    groups[(rd, w["folio"], w[f"{k}_locus_id"], tuple(w[f"{k}_word_indices"]))].append(w)
        for (rd, _, _, _), ws in groups.items():
            ws = sorted(ws, key=lambda w: w["order_in_line"])
            parts = [prep[w["word_id"]] for w in ws]
            ux0 = min(p[1] for p in parts)
            uy0 = min(p[2] for p in parts)
            ux1 = max(p[1] + p[3].shape[1] for p in parts)
            uy1 = max(p[2] + p[3].shape[0] for p in parts)
            union = np.zeros((uy1 - uy0, ux1 - ux0), bool)
            members = []
            for (w, x0, y0, mask, _) in parts:
                mm = np.zeros_like(union)
                mm[y0 - uy0:y0 - uy0 + mask.shape[0], x0 - ux0:x0 - ux0 + mask.shape[1]] = mask
                union |= mm
                members.append((w["word_id"], mm))
            edge_rows = [e for w in ws for e in edges.get(w["word_id"], [])]
            labels, widx = sequence(ws[0], rd)
            gs = graphs_for(ws[0], ux0, uy0, union, edge_rows, parts[0][4])
            if gs and labels:
                tasks.append(WordTask(ws[0], gs, {rd: (labels, widx, "merge")}, members))
    return tasks


def _confident(results, q: float):
    """Units of the words whose mean glyph cost is within the best ``q`` share."""
    per_word = [(np.mean(a.costs), t, rd, a) for t, rd, a in results]
    if not per_word:
        return []
    cut = np.quantile([x[0] for x in per_word], q)
    return [(t, rd, a) for c, t, rd, a in per_word if c <= cut]


def estimate(results, base: Model, gc: dict, use_shape: bool, page_scale: dict[str, float]) -> Model:
    p = gc["estimate"]
    widths, rasters = defaultdict(list), defaultdict(list)
    for (t, g), rd, a in _confident(results, p["confident_quantile"]):
        labels = t.sequences[rd][0]
        s = page_scale[t.word["folio"]]
        for k, lb in enumerate(labels):
            lo, hi = seg_extent(g, a.cuts[k], a.cuts[k + 1])
            widths[lb].append((hi - lo) / s)
            widths[lb[0]].append((hi - lo) / s)
            if use_shape:
                rasters[lb].append(seg_raster(g, a.cuts[k], a.cuts[k + 1]).astype(np.float32) / 255.0)
    est = {key: float(np.median(v)) for key, v in widths.items() if len(v) >= p["min_count"]}
    # Keys without enough confident units keep their previous value, brought to the estimated scale by the
    # median ratio of new to previous values over the estimated keys (widths are relative, the scale changes).
    ratios = [est[k] / base.rel_width[k] for k in est if k in base.rel_width and base.rel_width[k] > 0]
    scale = float(np.median(ratios)) if ratios else 1.0
    rel = {k: v * scale for k, v in base.rel_width.items()}
    rel.update(est)
    protos = {lb: np.mean(v, axis=0) for lb, v in rasters.items() if len(v) >= p["min_count"]} if use_shape else {}
    return Model(rel, base.width_sigma, base.cut_weight, base.link_weight, gc["shape_weight"] if use_shape else 0.0,
                 protos)


def unit_record(word_id, folio, g, method, pos, m, label, widx, cost, edges, alt, i=None, j=None, *,
                source, threshold, version, chash):
    ys, xs = np.nonzero(m)
    proj = g.proj(xs.astype(float), ys.astype(float)) if len(xs) else np.zeros(0)
    return {"word_id": word_id, "folio": folio, "source": source, "threshold": threshold,
            "unit_id": _id(word_id, method, pos, i, j, int(m.sum()), version),
            "method": method, "position": pos, "label": label,
            "family": label[0] if label and label[0].isupper() else None,
            "member": label[1:] if label and label[0].isupper() else None,
            "reader_word_index": widx, "edge_ids": edges,
            "x_min": float(xs.min() + g.x0) if len(xs) else None,
            "x_max": float(xs.max() + 1 + g.x0) if len(xs) else None,
            "y_min": float(ys.min() + g.y0) if len(ys) else None,
            "y_max": float(ys.max() + 1 + g.y0) if len(ys) else None,
            "axis_dx": g.axis[0], "axis_dy": g.axis[1], "reading_mode": getattr(g, "mode", "x"),
            "axis_min": float(proj.min()) if len(xs) else None,
            "axis_max": float(proj.max() + 1) if len(xs) else None,
            "area": int(m.sum()), "rle": rle.encode(m), "region_x0": g.x0, "region_y0": g.y0,
            "region_w": m.shape[1], "region_h": m.shape[0], "cost": cost, "alt_cut_after": list(alt),
            "layer_version": version, "config_hash": chash}


def word_record(word_id, folio, method, status, n_units, n_edges, total, kind, *, source, threshold, version, chash):
    return {"word_id": word_id, "folio": folio, "source": source, "threshold": threshold,
            "method": method, "status": status, "n_units": n_units, "n_edges": n_edges, "total_cost": total,
            "alignment_kind": kind, "layer_version": version, "config_hash": chash}


def run(cfg: Config, augment=None):
    gc = cfg["glyphs"]
    version, chash = cfg.layer_version(LAYER), cfg.hash
    tasks = load_tasks(cfg, augment)
    page_scale = defaultdict(list)
    for t in tasks:
        if t.members is None:
            g = t.graph
            height = t.word["h"]
            if g.reading_frame_model:
                ys, xs = np.nonzero(g.mask)
                # The S1 bounding box of a vertical word has its length in h.
                height = float(np.ptp(ys * g.axis[0] - xs * g.axis[1]) + 1)
            page_scale[t.word["folio"]].append(height)
    page_scale = {f: float(np.median(v)) for f, v in page_scale.items()}
    model = Model(dict(gc["width_prior"]), gc["width_sigma"], gc["cut_weight"], gc["link_weight"], 0.0, {})
    history = []
    results = []
    for it in range(gc["iterations"]):
        results = []
        for t in tasks:
            for rd, (labels, _, _) in t.sequences.items():
                cands = [(align(g, labels, model, gc["align"]), g) for g in t.graphs]
                cands = [(a, g) for a, g in cands if a is not None]
                if cands:
                    a, g = min(cands, key=lambda c: c[0].total)   # reading direction with the lower cost
                    results.append(((t, g), rd, a))
        history.append({"iteration": it + 1, "aligned": len(results),
                        "mean_cost": float(np.mean([np.mean(a.costs) for _, _, a in results])) if results else None,
                        "shape": bool(model.prototypes), "labels_with_width": len(model.rel_width),
                        "prototypes": len(model.prototypes)})
        log.info("iteration %d: %d reader alignments, mean glyph cost %.3f, %d prototypes", it + 1, len(results),
                 history[-1]["mean_cost"] or float("nan"), len(model.prototypes))
        if it + 1 < gc["iterations"]:
            model = estimate(results, model, gc, use_shape=it + 2 >= gc["shape_from_iteration"],
                             page_scale=page_scale)
    units, words_rows = [], []
    aligned = {(id(t), rd): (a, g) for (t, g), rd, a in results}

    provenance = dict(source=gc["source"], threshold=float(gc["threshold"]), version=version, chash=chash)
    unit_row = partial(unit_record, **provenance)
    word_row = partial(word_record, **provenance)

    for t in tasks:
        w, g = t.word, t.graph
        if t.members is not None:  # merge task: one reader, units shared out to the member boxes
            (rd, (labels, widx, _)), = t.sequences.items()
            a, ga = aligned.get((id(t), rd), (None, None))
            counts = defaultdict(int)
            if a:
                for k, lb in enumerate(labels):
                    i, j = a.cuts[k], a.cuts[k + 1]
                    m = seg_mask(ga, i, j)
                    owner = max(t.members, key=lambda mb: int((mb[1] & m).sum()))[0]
                    counts[owner] += 1
                    alt = a.alternatives[k] if k < len(a.alternatives) else []
                    units.append(unit_row(owner, w["folio"], ga, rd, k, m, lb, widx[k], a.costs[k], ga.edge_ids[i:j],
                                          alt, i, j))
            for wid, _ in t.members:
                words_rows.append(word_row(wid, w["folio"], rd, "aligned_merged" if a else "too_few_edges_merged",
                                           counts[wid], ga.n_edges if a else g.n_edges, a.total if a else None,
                                           "merge"))
            continue
        for rd in gc["readers"]:
            kind = w[f"{rd.lower()}_alignment"]
            if kind == "merge" and gc["segment_merges"]:
                continue  # reported by the merge task
            seq = t.sequences.get(rd)
            a, ga = aligned.get((id(t), rd), (None, None))
            status = "aligned" if a else ("too_few_edges" if seq else f"no_sequence:{kind}")
            words_rows.append(word_row(w["word_id"], w["folio"], rd, status, len(seq[0]) if a else 0, g.n_edges,
                                       a.total if a else None, seq[2] if seq else kind))
            if not a:
                continue
            labels, widx, _ = seq
            for k, lb in enumerate(labels):
                i, j = a.cuts[k], a.cuts[k + 1]
                alt = a.alternatives[k] if k < len(a.alternatives) else []
                units.append(unit_row(w["word_id"], w["folio"], ga, rd, k, seg_mask(ga, i, j), lb, widx[k], a.costs[k],
                                      ga.edge_ids[i:j], alt, i, j))
        # baselines
        bp = gc["baseline"]
        comps = baseline.components(g.mask, bp["min_component_px"])
        pieces = [pc for c in comps for pc in baseline.projection_split(c, bp["projection"])]
        for method, parts in (("cc", comps), ("cc_projection", pieces)):
            for pos, m in enumerate(parts):
                ranks = sorted(set(np.unique(g.rank_map[m]).tolist()) - {-1})
                units.append(unit_row(w["word_id"], w["folio"], g, method, pos, m, None, None, None,
                                      [g.edge_ids[r] for r in ranks], []))
            words_rows.append(word_row(w["word_id"], w["folio"], method, "aligned", len(parts), g.n_edges, None, None))
    return units, words_rows, history, model
