"""L10: attach L9 writing to L2 words, rebuild those words' pruned stroke graphs, rerun L5 and L6."""

from __future__ import annotations

import hashlib
import json
import logging
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.config import Config, hashed_part
from voynich_glyphs.glyphs import agreement
from voynich_glyphs.glyphs import run as glyphs_run
from voynich_glyphs.glyphs.baseline import components, projection_split_axis
from voynich_glyphs.glyphs.segment import principal_axis
from voynich_glyphs.recover.attach import Box, Part, Piece, attach, union_region
from voynich_glyphs.recover.pixels import remove_from_word, retain_word_ink, reviewed_pieces
from voynich_glyphs.recover.review import apply_reviews, review_policy
from voynich_glyphs.strokes.graph import extract, merge_degree2, prune, skeleton
from voynich_glyphs.strokes.run import page_bands

log = logging.getLogger(__name__)
LAYER = "l10"


def recover_hash(rc: dict) -> str:
    if rc.get("attachment_review", {}).get("enabled"):
        rc = {**rc, "attachment_review": review_policy(rc["attachment_review"])}
    return hashlib.sha256(json.dumps(hashed_part(rc), sort_keys=True).encode()).hexdigest()[:16]


def _id(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16]


def load_pieces(cfg: Config, rc: dict, l9_dir) -> list[Piece]:
    pc = rc["pieces"]
    rows = pq.read_table(l9_dir / "candidates.parquet",
                         columns=["folio", "cand_id", "origin", "verdict", "x0", "y0", "x1", "y1", "rle"]).to_pylist()
    out = []
    for r in rows:
        if r["verdict"] not in pc["verdicts"] or r["origin"] not in pc["origins"]:
            continue
        m = rle.decode(r["rle"], (r["y1"] - r["y0"], r["x1"] - r["x0"]))
        out.append(Piece(r["cand_id"], r["folio"], r["x0"], r["y0"], m))
    return out


def attach_all(cfg: Config, rc: dict, pieces: list[Piece],
               geometry_out=None) -> tuple[dict[str, list[Part]], list[dict]]:
    pieces_by = defaultdict(list)
    for p in pieces:
        pieces_by[p.folio].append(p)
    parts_by_word: dict[str, list[Part]] = defaultdict(list)
    rows = []
    bt = float(cfg["strokes"]["band"]["threshold"])
    for folio, ps in pieces_by.items():
        ws = pq.read_table(cfg.path_of("words") / "words.parquet", filters=[("folio", "=", folio)]).to_pylist()
        masks = pq.read_table(cfg.path_of("ink") / "masks.parquet",
                              filters=[("folio", "=", folio), ("source", "=", "S1"), ("threshold", "=", bt)]
                              ).to_pylist()
        bands = page_bands(cfg, folio, ws, masks) if ws else {}
        boxes = [Box(w["word_id"], w["box_x"], w["box_y"], w["box_x"] + w["box_w"], w["box_y"] + w["box_h"],
                     bands.get(w["word_id"]), w["line_id"]) for w in ws]
        body = float(np.median([w["box_h"] for w in ws])) if ws else 0.0
        if geometry_out is not None:
            geometry_out[folio] = boxes, body
        parts, prow = attach(ps, boxes, body, rc["attach"]) if boxes else (
            [], [{"cand_id": p.cand_id, "folio": folio, "n_px": int(p.mask.sum()), "status": "unattached",
                  "word_ids": []} for p in ps])
        for pt in parts:
            parts_by_word[pt.word_id].append(pt)
        rows += prow
        log.info("%s: %d writing pieces, %d attached, %d split, %d unattached", folio, len(ps),
                 sum(r["status"] == "attached" for r in prow), sum(r["status"] == "split" for r in prow),
                 sum(r["status"] == "unattached" for r in prow))
    return parts_by_word, rows


def pruned_edges(cfg: Config, rc: dict, word_id: str, x0: int, y0: int, mask: np.ndarray) -> list[dict]:
    """Pruned stroke graph of ``mask`` as L4-like edge rows (the fields L5 reads), as L4 builds it."""
    p = cfg["strokes"]["prune"]
    sk = skeleton(mask)
    g = merge_degree2(extract(prune(sk, merge_degree2(extract(sk)), p["spur_px"], p["min_isolated_px"])))
    v = rc["layer_version"]
    nid = [_id(word_id, "l10", "n", n.rc, v) for n in g.nodes]
    rows = []
    for e in g.edges:
        rc_ = np.array(e.path, float)
        rows.append({"word_id": word_id, "edge_id": _id(word_id, "l10", "e", e.path[0], e.path[-1], len(e.path), v),
                     "node_a": nid[e.a], "node_b": nid[e.b],
                     "path_x": (rc_[:, 1] + x0 + 0.5).tolist(), "path_y": (rc_[:, 0] + y0 + 0.5).tolist()})
    return rows


def free_units(cfg: Config, rc: dict, pieces: list[Piece], attach_rows: list[dict] | None = None, *,
               lossless=False, folio_numbers=False) -> list[dict]:
    """Unattached writing (no transcribed word on its line nearby) as unlabelled units, with L5's baselines:
    connected components, and components split at projection valleys along the piece's principal axis."""
    if attach_rows is not None:
        unattached = {r["cand_id"] for r in attach_rows if r["status"] == "unattached"}
        pieces = [pc for pc in pieces if pc.cand_id in unattached]
    bp, gc = cfg["glyphs"]["baseline"], cfg["glyphs"]
    v, rh = rc["layer_version"], recover_hash(rc)
    rows = []
    for pc in pieces:
        axis = principal_axis(pc.mask, gc["axis"]["min_elongation"])
        # Every nonempty component is writing in the reviewed output, including single pixels.
        comps = components(pc.mask, 1 if lossless else bp["min_component_px"])
        split = [q for c in comps for q in projection_split_axis(c, axis, bp["projection"])]
        methods = (("folio_number", split),) if folio_numbers else (("cc", comps), ("cc_projection", split))
        for method, parts in methods:
            for pos, m in enumerate(parts):
                ys, xs = np.nonzero(m)
                y0, x0 = int(ys.min()), int(xs.min())
                crop = m[y0:ys.max() + 1, x0:xs.max() + 1]
                rows.append({"folio": pc.folio, "cand_id": pc.cand_id,
                             "unit_id": _id(pc.folio, pc.cand_id, method, pos, int(m.sum()), v),
                             "method": method, "position": pos, "axis_dx": axis[0], "axis_dy": axis[1],
                             "x_min": float(pc.x0 + x0), "x_max": float(pc.x0 + xs.max() + 1),
                             "y_min": float(pc.y0 + y0), "y_max": float(pc.y0 + ys.max() + 1),
                             "area": int(m.sum()), "rle": rle.encode(crop), "region_x0": pc.x0 + x0,
                             "region_y0": pc.y0 + y0, "region_w": crop.shape[1], "region_h": crop.shape[0],
                             "layer_version": v, "config_hash": cfg.hash, "recover_config_hash": rh})
    if not folio_numbers and cfg.data.get("recover", {}).get("free_segmentation"):
        from voynich_glyphs.recover.free_quality import refine_rows
        return refine_rows(rows, cfg)
    return rows


def run(cfg: Config, rc: dict, l9_dir):
    pieces = load_pieces(cfg, rc, l9_dir)
    geometry = {} if rc.get("attachment_review", {}).get("enabled") else None
    parts_by_word, attach_rows = attach_all(cfg, rc, pieces, geometry)
    review = apply_reviews(cfg, rc, parts_by_word, attach_rows, geometry)
    removed, page_pieces, ordinary = defaultdict(list), defaultdict(list), defaultdict(list)
    altered = set()
    if review is not None:
        for piece in pieces:
            page_pieces[piece.folio].append(piece)
        for route in review.routes:
            if route.route != "kept":
                removed[route.folio].append(route.part)
                altered.add(route.part.word_id)
                if route.recipient is not None:
                    altered.add(route.recipient)
    recovered: dict[str, tuple[int, int, np.ndarray]] = {}  # word_id -> recovered-only pixels in the task region

    def augment(w, x0, y0, mask):
        parts = parts_by_word.get(w["word_id"])
        changed = remove_from_word(mask, x0, y0, removed.get(w["folio"], ()))
        if changed or w["word_id"] in altered:
            # L9 pixels have their own conserved route. Track the existing word ink independently.
            original = mask.copy()
            remove_from_word(original, x0, y0, page_pieces[w["folio"]])
            if original.any():
                ordinary[w["folio"]].append(Part(w["word_id"], "", x0, y0, original))
        if not parts:
            if changed:
                return x0, y0, mask, pruned_edges(cfg, rc, w["word_id"], x0, y0, mask)
            return None
        ux0, uy0, union, rec = union_region(x0, y0, mask, parts)
        if rec.any():
            recovered[w["word_id"]] = (ux0, uy0, rec)
        elif not changed:
            return None
        return ux0, uy0, union, pruned_edges(cfg, rc, w["word_id"], ux0, uy0, union)

    units, words, history, model = glyphs_run.run(cfg, augment)
    overlap = agreement.span_iou
    extra = {}
    if "faint" in cfg.data and "source_config" not in cfg["faint"]:
        from voynich_glyphs.glyphs.faint_build import shared_frame_overlap
        from voynich_glyphs.recover.faint import compose_faint, retain_previous_faint

        added_ids, blocked, reader_words = compose_faint(cfg, units, words, removed, pieces, parts_by_word)
        if added_ids:
            overlap = shared_frame_overlap(added_ids)
        extra["faint"] = {"added_reader_units": len(added_ids), "rescued_reader_words": reader_words}
        if review is not None:
            retain_previous_faint(cfg, rc["comparison_dir"], blocked, page_pieces, ordinary)
    if ordinary:
        retain_word_ink(ordinary, units, words, cfg, rc)
    rh, gc = recover_hash(rc), cfg["glyphs"]
    for u in units:
        r = recovered.get(u["word_id"])
        n = 0
        if r is not None and u["rle"]:
            ux0, uy0, rec = r
            m = rle.decode(u["rle"], (u["region_h"], u["region_w"]))
            ys, xs = np.nonzero(m)
            ys, xs = ys + u["region_y0"] - uy0, xs + u["region_x0"] - ux0
            ok = (ys >= 0) & (ys < rec.shape[0]) & (xs >= 0) & (xs < rec.shape[1])
            n = int(rec[ys[ok], xs[ok]].sum())
        u["recovered_px"] = n
        u["recover_config_hash"] = rh
    for w in words:
        r = recovered.get(w["word_id"])
        w["recovered_px"] = int(r[2].sum()) if r is not None else 0
        w["recover_config_hash"] = rh
    pos, wrows = agreement.compare(units, gc["readers"], gc["qa"]["baseline_method"], gc["qa"]["iou_threshold"],
                                   cfg.layer_version("l6"), cfg.hash, overlap=overlap)
    for r in pos + wrows:
        r["recover_config_hash"] = rh
    for r in attach_rows:
        r.update({"config_hash": cfg.hash, "recover_config_hash": rh})
    for r in units + words + pos + wrows + attach_rows:  # unit ids keep L5's version: unchanged units match L5
        r["layer_version"] = rc["layer_version"]
    log.info("%d words with recovered ink (%d px)", len(recovered), sum(int(r[2].sum()) for r in recovered.values()))
    if review is None:
        free = free_units(cfg, rc, pieces, attach_rows)
    else:
        provenance = {"layer_version": rc["layer_version"], "config_hash": cfg.hash, "recover_config_hash": rh}
        normal, numbers, routes, excluded, counts = reviewed_pieces(
            pieces, review.routes, units, gc["readers"], provenance)
        free = free_units(cfg, rc, normal, lossless=True)
        free += free_units(cfg, rc, numbers, lossless=True, folio_numbers=True)
        if sum(u["area"] for u in free if u["method"] == "cc_projection") != counts["free"]:
            raise ValueError("Free-unit masks lost recovered writing pixels")
        if sum(u["area"] for u in free if u["method"] == "folio_number") != counts["folio_number"]:
            raise ValueError("Folio-number masks lost recovered writing pixels")
        extra.update(attachment_routes=routes, excluded_pieces=excluded, writing_pixels=counts)
    log.info("%d unattached pieces as %d free units (cc_projection)", sum(r["status"] == "unattached" for r in attach_rows),
             sum(r["method"] == "cc_projection" for r in free))
    return {"attachments": attach_rows, "free_units": free, "units": units, "words": words, "positions": pos, "agreement": wrows,
            "history": history, "model": model, "recovered": recovered, "attachment_review": review.metadata if review else None, **extra}
