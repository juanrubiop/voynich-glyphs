"""QA for L5/L6 (SPEC section 8): reader agreement, consistency of shapes within each label (distance to the
label prototype, outliers), consistency of a label across hands, per-page sheets of glyph units grouped by
label, and per-page disagreement maps. Proxies, not accuracy."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.glyphs.agreement import agreement_fraction, summarize
from voynich_glyphs.glyphs.segment import shape_raster
from voynich_glyphs.images import load_s1
from voynich_glyphs.rings import PageLayout


def unit_raster(u: dict, reading_frame: bool = False) -> np.ndarray:
    m = rle.decode(u["rle"], (u["region_h"], u["region_w"]))
    axis = (u["axis_dx"], u["axis_dy"]) if reading_frame and u["reading_mode"] not in ("line", "x") else None
    return shape_raster(m, axis).astype(np.float32) / 255.0


def _crop(rgb, u, pad, size):
    x0, x1 = int(u["x_min"]) - pad, int(u["x_max"]) + pad
    y0, y1 = int(u["y_min"]) - pad, int(u["y_max"]) + pad
    c = rgb[max(y0, 0):y1, max(x0, 0):x1].copy()
    m = rle.decode(u["rle"], (u["region_h"], u["region_w"]))
    mm = np.zeros(rgb.shape[:2], bool)
    mm[u["region_y0"]:u["region_y0"] + u["region_h"], u["region_x0"]:u["region_x0"] + u["region_w"]] = m
    sub = mm[max(y0, 0):y1, max(x0, 0):x1]
    c[sub] = (0.55 * c[sub] + 0.45 * np.array([0, 0, 255])).astype(np.uint8)
    h, w = c.shape[:2]
    k = size / max(h, w, 1)
    c = cv2.resize(c, (max(int(w * k), 1), max(int(h * k), 1)), interpolation=cv2.INTER_AREA)
    out = np.full((size, size, 3), 255, np.uint8)
    out[:c.shape[0], :c.shape[1]] = c
    return out


def sheets(cfg: Config, units: list[dict], word_rows: list[dict]) -> None:
    q = cfg["glyphs"]["qa"]
    qdir = cfg.path_of("qa") / "glyphs"
    qdir.mkdir(parents=True, exist_ok=True)
    words = {r["word_id"]: r for r in pq.read_table(cfg.path_of("words") / "words.parquet").to_pylist()}
    frac = agreement_fraction(word_rows)
    by_page = defaultdict(list)
    for u in units:
        if u["method"] == q["sheet_method"] and u["x_min"] is not None:
            by_page[u["folio"]].append(u)
    for folio, us in by_page.items():
        rgb = cv2.cvtColor(load_s1(cfg, folio), cv2.COLOR_RGB2BGR)
        by_label = defaultdict(list)
        for u in us:
            by_label[u["label"]].append(u)
        rows = []
        for lb, lst in sorted(by_label.items(), key=lambda t: -len(t[1])):
            tiles = [_crop(rgb, u, q["crop_pad_px"], q["tile_px"]) for u in lst[:q["per_label"]]]
            head = np.full((q["tile_px"], q["tile_px"], 3), 255, np.uint8)
            cv2.putText(head, f"{lb}", (4, q["tile_px"] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            cv2.putText(head, f"n={len(lst)}", (4, q["tile_px"] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 80), 1)
            row = np.hstack([head] + tiles)
            rows.append(row)
        wmax = max(r.shape[1] for r in rows)
        sheet = np.vstack([cv2.copyMakeBorder(r, 0, 2, 0, wmax - r.shape[1], cv2.BORDER_CONSTANT,
                                              value=(255, 255, 255)) for r in rows])
        cv2.imwrite(str(qdir / f"{folio}_{q['sheet_method']}_units.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
        # disagreement map: word polygons coloured by the share of positions on which all readers agree
        k = q["map_scale"]
        img = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        for wid, wr in words.items():
            if wr["folio"] != folio:
                continue
            pts = (np.c_[wr["polygon_x"], wr["polygon_y"]] * k).astype(np.int32)
            f = frac.get(wid)
            colour = (160, 160, 160) if f is None else (0, int(200 * f), int(230 * (1 - f)))
            cv2.polylines(img, [pts], True, colour, 2)
        cv2.imwrite(str(qdir / f"{folio}_agreement.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])


def report(cfg: Config, units: list[dict], word_rows: list[dict], history: list[dict]) -> Path:
    gc = cfg["glyphs"]
    q = gc["qa"]
    readers = gc["readers"]
    words = {r["word_id"]: r for r in pq.read_table(cfg.path_of("words") / "words.parquet").to_pylist()}
    al = pq.read_table(cfg.path_of("glyphs") / "words.parquet").to_pylist()
    out: list[str] = []
    w = out.append
    w("# L5 glyph hypotheses and L6 reader agreement: QA report")
    w("")
    w(f"Config hash `{cfg.hash}`. Units: each reader's {gc['units'].upper()} codes aligned to the {gc['source']} "
      f"stroke graph (threshold {gc['threshold']}, pruned); baselines `cc` (connected components) and "
      "`cc_projection` (components split at projection minima). Figures are proxies, not accuracy: readers share "
      "the same stroke graph and width model, so geometric agreement is partly built in; label agreement is "
      "not. Sheets: `qa/glyphs/<folio>_" + q["sheet_method"] + "_units.jpg` (units grouped by label, mask in red); "
      "maps: `qa/glyphs/<folio>_agreement.jpg` (word outline green: all readers agree at every position, red: "
      "at none, grey: not all readers segmented).")
    w("")
    w("## Alignment passes")
    w("")
    w("| pass | reader alignments | mean glyph cost | shape prototypes |")
    w("|---|---|---|---|")
    for h in history:
        cost = f"{h['mean_cost']:.3f}" if h["mean_cost"] is not None else "—"
        w(f"| {h['iteration']} | {h['aligned']} | {cost} | {h['prototypes']} |")
    w("")
    st = defaultdict(lambda: defaultdict(int))
    for r in al:
        st[r["method"]][r["status"].split(":")[0]] += 1
    w("Word status per method: " + "; ".join(f"{m}: " + ", ".join(f"{k} {v}" for k, v in sorted(d.items()))
                                             for m, d in st.items()) + ".")
    w("")
    w(f"## Reader agreement (span IoU >= {q['iou_threshold']})")
    w("")
    w("Share of method A's units with a coinciding unit of method B; of those, same STA family and same member.")
    w("")
    w("| A | B | units | geometry | same family | same member |")
    w("|---|---|---|---|---|---|")
    agg = summarize(word_rows, key=lambda r: (r["method_a"], r["method_b"]))
    for (a, b), (n, g, f, m) in sorted(agg.items()):
        fam = f"{f / max(n, 1):.1%}" if b in readers else "-"
        mem = f"{m / max(n, 1):.1%}" if b in readers else "-"
        w(f"| {a} | {b} | {int(n)} | {g / max(n, 1):.1%} | {fam} | {mem} |")
    w("")
    w("Per page: share of positions where all readers agree in geometry and STA family (first reader's units).")
    w("")
    w("| folio | words with all readers | positions | all agree |")
    w("|---|---|---|---|")
    pp = defaultdict(lambda: [0, 0, 0])
    for r in word_rows:
        if r["method_b"] == "all":
            pp[r["folio"]][0] += 1
            pp[r["folio"]][1] += r["n_a"]
            pp[r["folio"]][2] += r["n_same_family"]
    for f, (nw, npos, nall) in pp.items():
        w(f"| {f} | {nw} | {npos} | {nall / max(npos, 1):.1%} |")
    w("")
    # Shape-consistency rasters use the same per-page reading frame as L5 prototypes.
    reading_frames = {f: PageLayout.from_config(cfg, f).reading_frame_model for f in cfg.pilot_folios}
    meth = q["sheet_method"]
    lab = defaultdict(list)
    for u in units:
        if u["method"] == meth and u["x_min"] is not None:
            lab[u["label"]].append(u)
    w(f"## Shape consistency within labels ({meth})")
    w("")
    w("Distance of each unit's normalised raster to its label's mean raster (mean squared difference relative "
      f"to the prototype's energy); labels with at least {q['min_label_count']} units. Outliers: the "
      f"{q['outliers']} most distant units.")
    w("")
    w("| label | units | median distance | 90th percentile | outlier unit ids |")
    w("|---|---|---|---|---|")
    protos = {}
    for lb, lst in sorted(lab.items(), key=lambda t: -len(t[1])):
        if len(lst) < q["min_label_count"]:
            continue
        r = np.stack([unit_raster(u, reading_frames[u["folio"]]) for u in lst])
        p = r.mean(0)
        protos[lb] = p
        d = ((r - p) ** 2).mean((1, 2)) / max(float((p ** 2).mean()), 1e-6)
        order = np.argsort(-d)[:q["outliers"]]
        w(f"| {lb} | {len(lst)} | {np.median(d):.2f} | {np.percentile(d, 90):.2f} | "
          + ", ".join(f"`{lst[i]['unit_id']}`" for i in order) + " |")
    w("")
    w(f"## Consistency across hands ({meth})")
    w("")
    w(f"Distance between per-hand prototypes of the same label ($H, Lisa Fagin Davis's hands), for labels with "
      f"at least {q['min_hand_count']} units in each hand compared; same measure as above.")
    w("")
    hands = sorted({words[u["word_id"]]["hand"] for us in lab.values() for u in us if words[u["word_id"]]["hand"]})
    w("| label | " + " | ".join(f"hand {h} n" for h in hands) + " | max pairwise distance | pair |")
    w("|---|" + "---|" * (len(hands) + 2))
    for lb, lst in sorted(lab.items(), key=lambda t: -len(t[1])):
        per = defaultdict(list)
        for u in lst:
            per[words[u["word_id"]]["hand"]].append(u)
        ok = {h: np.stack([unit_raster(u, reading_frames[u["folio"]]) for u in v]).mean(0) for h, v in per.items()
              if h and len(v) >= q["min_hand_count"]}
        if len(ok) < 2:
            continue
        best = (0.0, None)
        for h1 in ok:
            for h2 in ok:
                if h1 < h2:
                    energy = max(float((((ok[h1] + ok[h2]) / 2) ** 2).mean()), 1e-6)
                    d = float(((ok[h1] - ok[h2]) ** 2).mean()) / energy
                    best = max(best, (d, f"{h1}-{h2}"))
        w(f"| {lb} | " + " | ".join(str(len(per.get(h, []))) for h in hands) + f" | {best[0]:.2f} | {best[1]} |")
    path = cfg.path_of("qa") / "glyphs" / "report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path
