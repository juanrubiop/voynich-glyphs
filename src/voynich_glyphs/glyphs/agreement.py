"""L6 reader agreement (SPEC section 5): for each word and glyph position, do the readers' segmentations
coincide in geometry, and do their labels map to the same STA family and member?"""

from __future__ import annotations

import itertools
from collections import defaultdict

import numpy as np


def span_iou(a: dict, b: dict) -> float:
    """Overlap of two units along the reading axis (the first unit's axis; units of opposite directions are
    compared on the same line with the sign flipped)."""
    if a["axis_min"] is None or b["axis_min"] is None:
        return 0.0
    if a["axis_dx"] * b["axis_dx"] + a["axis_dy"] * b["axis_dy"] < 0:
        b0, b1 = -b["axis_max"], -b["axis_min"]
    elif (a["axis_dx"], a["axis_dy"]) != (b["axis_dx"], b["axis_dy"]):
        # different axes (reader alignment vs a baseline on x): fall back to the x extent
        a0, a1, b0, b1 = a["x_min"], a["x_max"], b["x_min"], b["x_max"]
        inter = max(0.0, min(a1, b1) - max(a0, b0))
        union = max(a1, b1) - min(a0, b0)
        return inter / union if union > 0 else 0.0
    else:
        b0, b1 = b["axis_min"], b["axis_max"]
    a0, a1 = a["axis_min"], a["axis_max"]
    inter = max(0.0, min(a1, b1) - max(a0, b0))
    union = max(a1, b1) - min(a0, b0)
    return inter / union if union > 0 else 0.0


def compare(units: list[dict], methods: list[str], baseline: str | None, iou_thr: float, version: str,
            chash: str, *, overlap=span_iou) -> tuple[list[dict], list[dict]]:
    """Positions table (each unit of method A against its best-overlapping unit of method B) and words table
    (per word and pair, counts; plus agreement of all readers)."""
    by = defaultdict(lambda: defaultdict(list))
    for u in units:
        by[u["word_id"]][u["method"]].append(u)
    pairs = list(itertools.permutations(methods, 2)) + ([(m, baseline) for m in methods] if baseline else [])
    pos_rows, word_rows = [], []
    for wid, per in by.items():
        folio = next(iter(per.values()))[0]["folio"]
        for a, b in pairs:
            ua, ub = sorted(per.get(a, []), key=lambda u: u["position"]), per.get(b, [])
            if not ua or not ub:
                continue
            n_geo = n_fam = n_mem = 0
            for u in ua:
                best = max(ub, key=lambda v: overlap(u, v))
                iou = overlap(u, best)
                geo = iou >= iou_thr
                fam = bool(geo and u["family"] is not None and u["family"] == best["family"])
                mem = bool(fam and u["member"] == best["member"])
                n_geo += geo
                n_fam += fam
                n_mem += mem
                pos_rows.append({"word_id": wid, "folio": folio, "method_a": a, "position_a": u["position"],
                                 "label_a": u["label"], "method_b": b, "position_b": best["position"],
                                 "label_b": best["label"], "iou": iou, "geometry_agree": geo,
                                 "same_family": fam if b != baseline else None,
                                 "same_member": mem if b != baseline else None,
                                 "layer_version": version, "config_hash": chash})
            word_rows.append({"word_id": wid, "folio": folio, "method_a": a, "method_b": b, "n_a": len(ua),
                              "n_b": len(ub), "n_geometry_agree": n_geo,
                              "n_same_family": n_fam if b != baseline else None,
                              "n_same_member": n_mem if b != baseline else None,
                              "layer_version": version, "config_hash": chash})
        # all readers: positions of the first reader where every other reader has a coinciding unit of the same
        # family
        present = [m for m in methods if per.get(m)]
        if len(present) == len(methods):
            ref = sorted(per[methods[0]], key=lambda u: u["position"])
            n_all = 0
            for u in ref:
                ok = True
                for m in methods[1:]:
                    best = max(per[m], key=lambda v: overlap(u, v))
                    if not (overlap(u, best) >= iou_thr and best["family"] == u["family"]):
                        ok = False
                        break
                n_all += ok
            word_rows.append({"word_id": wid, "folio": folio, "method_a": methods[0], "method_b": "all",
                              "n_a": len(ref), "n_b": None, "n_geometry_agree": None,
                              "n_same_family": n_all, "n_same_member": None,
                              "layer_version": version, "config_hash": chash})
    return pos_rows, word_rows


def agreement_fraction(word_rows: list[dict]) -> dict[str, float]:
    """word_id -> share of the first reader's positions on which all readers agree (geometry and family)."""
    return {r["word_id"]: r["n_same_family"] / max(r["n_a"], 1) for r in word_rows if r["method_b"] == "all"}


def summarize(word_rows: list[dict], key) -> dict:
    agg = defaultdict(lambda: np.zeros(4))
    for r in word_rows:
        if r["method_b"] == "all":
            continue
        k = key(r)
        agg[k] += [r["n_a"], r["n_geometry_agree"], r["n_same_family"] or 0, r["n_same_member"] or 0]
    return agg
