"""QA for L4 (SPEC section 8): edge persistence across the threshold sweep, and strokes present in S2
but absent from S1 and the reverse. Proxies, not accuracy."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from voynich_glyphs.config import Config
from voynich_glyphs.images import load_s1


def _raster(edges: list[dict], x0: int, y0: int, w: int, h: int) -> np.ndarray:
    m = np.zeros((h, w), np.uint8)
    for e in edges:
        c = np.clip(np.round(np.array(e["path_x"]) - 0.5 - x0).astype(int), 0, w - 1)
        r = np.clip(np.round(np.array(e["path_y"]) - 0.5 - y0).astype(int), 0, h - 1)
        m[r, c] = 1
    return m


def _unmatched(edges: list[dict], other: np.ndarray, x0: int, y0: int, tol: float, frac: float) -> list[dict]:
    """Edges of one graph not covered by the other graph's skeleton (less than ``frac`` of the path within
    ``tol`` px)."""
    dt = cv2.distanceTransform((other == 0).astype(np.uint8), cv2.DIST_L2, 3) if other.any() else None
    out = []
    for e in edges:
        if dt is None:
            out.append(e)
            continue
        c = np.clip(np.round(np.array(e["path_x"]) - 0.5 - x0).astype(int), 0, other.shape[1] - 1)
        r = np.clip(np.round(np.array(e["path_y"]) - 0.5 - y0).astype(int), 0, other.shape[0] - 1)
        if (dt[r, c] <= tol).mean() < frac:
            out.append(e)
    return out


def report(cfg: Config) -> Path:
    sc = cfg["strokes"]
    q = sc["qa"]
    d = cfg.path_of("strokes")
    # scalar columns for every edge as arrays; the paths are read only for pages that have S2 graphs
    sc_cols = ["folio", "source", "threshold", "pruned", "length", "persist_n"]
    st = pq.read_table(d / "edges.parquet", columns=sc_cols)
    E = {c: st.column(c).to_numpy(zero_copy_only=False) for c in sc_cols}
    n_edges = st.num_rows
    del st
    graphs = pq.read_table(d / "graphs.parquet").to_pylist()
    nsweep = len(sc["persistence"]["sweep"])
    out: list[str] = []
    w = out.append
    w("# L4 strokes: QA report")
    w("")
    w(f"Config hash `{cfg.hash}`. {len(graphs)} graphs, {n_edges} edges. Figures are proxies (SPEC section 8).")
    w("")
    w("## Persistence (S1, pruned graphs)")
    w("")
    w(f"Share of edges surviving at every one of the {nsweep} sweep thresholds, at some, and the median number "
      "of thresholds survived; long edges are expected to persist more than short ones.")
    w("")
    w("| graph threshold | edges | all thresholds | median thresholds survived | edges < "
      f"{q['short_px']} px: all thresholds | edges >= {q['short_px']} px: all thresholds |")
    w("|---|---|---|---|---|---|")
    s1p = (E["source"] == "S1") & E["pruned"]
    full_all = E["persist_n"] == nsweep
    short_all = E["length"] < q["short_px"]
    for t in sc["s1_thresholds"]:
        sel = s1p & (E["threshold"] == t)
        if not sel.any():
            continue
        short, long_ = full_all[sel & short_all], full_all[sel & ~short_all]
        w(f"| {t} | {int(sel.sum())} | {np.mean(full_all[sel]):.1%} | {np.median(E['persist_n'][sel]):.0f} | "
          f"{np.mean(short) if len(short) else float('nan'):.1%} | "
          f"{np.mean(long_) if len(long_) else float('nan'):.1%} |")
    w("")
    w("Per page at the comparison threshold:")
    w("")
    w("| folio | edges | all thresholds | raw edges | pruned edges |")
    w("|---|---|---|---|---|")
    ct = q["compare_threshold"]
    s1c = (E["source"] == "S1") & (E["threshold"] == ct)
    folio_of = E["folio"]
    order = np.argsort(folio_of, kind="stable")
    bounds = {}
    uniq, starts = np.unique(folio_of[order], return_index=True)
    for k, f in enumerate(uniq):
        bounds[f] = order[starts[k]:starts[k + 1] if k + 1 < len(starts) else len(order)]
    for folio in dict.fromkeys(g["folio"] for g in graphs):
        idx = bounds.get(folio, np.zeros(0, int))
        idx = idx[s1c[idx]]
        pe = idx[E["pruned"][idx]]
        with np.errstate(invalid="ignore", divide="ignore"):
            share = np.mean(full_all[pe]) if len(pe) else np.float64("nan")
        w(f"| {folio} | {len(pe)} | {share:.1%} | {int((~E['pruned'][idx]).sum())} | {len(pe)} |")
    s2_folios = sorted(set(folio_of[(E["source"] != "S1")].tolist()))
    del E, folio_of, order, bounds
    cols = ["word_id", "folio", "source", "threshold", "pruned", "path_x", "path_y", "length", "persist_n",
            "persist_lo", "persist_hi", "center_x", "center_y"]
    edges = pq.read_table(d / "edges.parquet", columns=cols,
                          filters=[("folio", "in", s2_folios), ("pruned", "=", True), ("threshold", "=", ct)]
                          ).to_pylist() if s2_folios else []
    w("")
    w(f"## S1 against S2 (pruned graphs, threshold {ct})")
    w("")
    w(f"An edge is matched when at least {q['match_fraction']:.0%} of its path lies within {q['match_tol_px']} px "
      "of the other source's skeleton. S2-only edges are candidates for detail lost in S1; S1-only edges are "
      "candidates for noise or for ink the band does not show.")
    w("")
    by = defaultdict(list)
    for e in edges:
        if e["pruned"] and e["threshold"] == ct:
            by[(e["word_id"], e["source"])].append(e)
    gbox = {(g["word_id"], g["source"]): g for g in graphs if g["pruned"] and g["threshold"] == ct}
    rows = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0, 0])
    examples = defaultdict(list)
    for (wid, src), es in by.items():
        if src == "S1" or (wid, "S1") not in by:
            continue
        g = gbox[(wid, src)]
        x0, y0, ww, hh = g["x0"], g["y0"], g["w"], g["h"]
        s1 = by[(wid, "S1")]
        r1, r2 = _raster(s1, x0, y0, ww, hh), _raster(es, x0, y0, ww, hh)
        only2 = _unmatched(es, r1, x0, y0, q["match_tol_px"], q["match_fraction"])
        only1 = _unmatched(s1, r2, x0, y0, q["match_tol_px"], q["match_fraction"])
        st = rows[(g["folio"], src)]
        st[0] += sum(e["length"] for e in es)
        st[1] += sum(e["length"] for e in only2)
        st[2] += sum(e["length"] for e in s1)
        st[3] += sum(e["length"] for e in only1)
        st[4] += len(only2)
        st[5] += len(only1)
        examples[src].append((sum(e["length"] for e in only2), wid, g, s1, es, only2))
    w("| folio | source | S2 edge length px | S2-only share | S2-only edges | S1 edge length px | S1-only share | S1-only edges |")
    w("|---|---|---|---|---|---|---|---|")
    for (folio, src), (l2, o2, l1, o1, n2, n1) in sorted(rows.items()):
        w(f"| {folio} | {src} | {l2:.0f} | {o2 / max(l2, 1):.1%} | {n2} | {l1:.0f} | {o1 / max(l1, 1):.1%} | {n1} |")
    w("")
    qdir = cfg.path_of("qa") / "strokes"
    qdir.mkdir(parents=True, exist_ok=True)
    for src, ex in examples.items():
        ex.sort(key=lambda t: -t[0])
        tiles = []
        for _, wid, g, s1, es, only2 in ex[:q["examples"]]:
            rgb = cv2.cvtColor(load_s1(cfg, g["folio"]), cv2.COLOR_RGB2BGR)
            x0, y0, ww, hh = g["x0"], g["y0"], g["w"], g["h"]
            k = q["example_scale"]
            crop = cv2.resize(rgb[y0:y0 + hh, x0:x0 + ww], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
            for group, colour in ((s1, (255, 120, 0)), (es, (0, 160, 0)), (only2, (0, 0, 255))):
                for e in group:
                    pts = np.c_[(np.array(e["center_x"]) - x0) * k, (np.array(e["center_y"]) - y0) * k].astype(np.int32)
                    cv2.polylines(crop, [pts], False, colour, 2 if group is only2 else 1)
            tiles.append(crop)
        if tiles:
            hmax = max(t.shape[0] for t in tiles)
            row = np.hstack([cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 8, cv2.BORDER_CONSTANT,
                                                value=(255, 255, 255)) for t in tiles])
            cv2.imwrite(str(qdir / f"s2_only_{src}.jpg"), row, [cv2.IMWRITE_JPEG_QUALITY, q["jpeg_quality"]])
    w(f"Examples with the most S2-only length per source: `qa/strokes/s2_only_<source>.jpg` (blue: S1 "
      "centrelines, green: S2, red: S2-only edges).")
    path = qdir / "report.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path
