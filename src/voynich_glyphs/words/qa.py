"""QA report for L2 (Markdown plus a CSV of alignment exceptions). All figures are proxies."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from voynich_glyphs.config import Config

KINDS = ("1:1", "merge", "split", "unmatched")


def _overlaps(rows: list[dict], min_iou: float) -> int:
    """Pairs of snapped boxes on a page whose intersection over the smaller box reaches ``min_iou``."""
    n = 0
    by = defaultdict(list)
    for r in rows:
        if r["snapped"]:
            by[r["folio"]].append((r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]))
    for bs in by.values():
        a = np.array(bs)
        for i in range(len(a)):
            ix0 = np.maximum(a[i, 0], a[i + 1:, 0])
            iy0 = np.maximum(a[i, 1], a[i + 1:, 1])
            ix1 = np.minimum(a[i, 2], a[i + 1:, 2])
            iy1 = np.minimum(a[i, 3], a[i + 1:, 3])
            inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
            area = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
            small = np.minimum(area[i], area[i + 1:])
            n += int(np.sum(inter / np.maximum(small, 1) >= min_iou))
    return n


def report(cfg: Config) -> Path:
    rows = pq.read_table(cfg.path_of("words") / "words.parquet").to_pylist()
    readers = cfg["words"]["readers"]
    q = cfg["words"]["qa"]
    out: list[str] = []
    w = out.append
    w("# L2 words: QA report")
    w("")
    w(f"Config hash `{cfg.hash}`. {len(rows)} word boxes. Figures are proxies (SPEC section 8), not accuracy. "
      "Overlays: `qa/words/<folio>_words.jpg` (grey: registered box; polygon colour: ZL alignment, green 1:1, "
      "blue merge, orange split, red unmatched). Full list of merges, splits and unmatched words: "
      "`qa/words/alignment_exceptions.csv`.")
    w("")
    w("## Reader alignment (share of boxes aligned 1:1)")
    w("")
    w("| folio | boxes | linked to IT | " + " | ".join(readers) + " |")
    w("|---|---|---|" + "---|" * len(readers))
    folios = list(dict.fromkeys(r["folio"] for r in rows))
    for f in folios + ["all"]:
        rs = rows if f == "all" else [r for r in rows if r["folio"] == f]
        cells = []
        for rd in readers:
            n = sum(r[f"{rd.lower()}_alignment"] == "1:1" for r in rs)
            cells.append(f"{100 * n / len(rs):.1f}%" if rs else "—")
        linked = sum(r["it_locus_id"] is not None for r in rs)
        w(f"| {f} | {len(rs)} | {linked} | " + " | ".join(cells) + " |")
    w("")
    w("| reader | " + " | ".join(KINDS) + " | identical word (1:1, cost 0) |")
    w("|---|" + "---|" * (len(KINDS) + 1))
    for rd in readers:
        k = rd.lower()
        c = Counter(r[f"{k}_alignment"] for r in rows)
        same = sum(1 for r in rows if r[f"{k}_alignment"] == "1:1" and r[f"{k}_cost"] == 0)
        w(f"| {rd} | " + " | ".join(str(c[x]) for x in KINDS) + f" | {same} |")
    w("")
    w("## Separators after the aligned word (per reader)")
    w("")
    seps = sorted({r[f"{rd.lower()}_sep_after"] for r in rows for rd in readers} - {None})
    w("| reader | " + " | ".join(seps) + " |")
    w("|---|" + "---|" * len(seps))
    for rd in readers:
        c = Counter(r[f"{rd.lower()}_sep_after"] for r in rows)
        w(f"| {rd} | " + " | ".join(str(c[s]) for s in seps) + " |")
    w("")
    w("## Snapping to ink")
    w("")
    snapped = [r for r in rows if r["snapped"]]
    ratio = [r["w"] * r["h"] / max(r["box_w"] * r["box_h"], 1) for r in snapped]
    w(f"- Snapped: {len(snapped)} of {len(rows)} boxes; the rest keep the registered box.")
    if ratio:
        w(f"- Snapped area / registered area: median {np.median(ratio):.2f}, 10th percentile "
          f"{np.percentile(ratio, 10):.2f}, 90th {np.percentile(ratio, 90):.2f}.")
    w(f"- Pairs of snapped boxes overlapping by at least {q['overlap_fraction']:.0%} of the smaller box "
      f"(a proxy for words sharing ink or lines merged): {_overlaps(rows, q['overlap_fraction'])}.")
    w("")
    path = cfg.path_of("qa") / "words" / "report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    with (path.parent / "alignment_exceptions.csv").open("w", newline="", encoding="utf-8") as fh:
        cw = csv.writer(fh)
        cw.writerow(["folio", "line_id", "box_index", "it_word", "reader", "alignment", "reader_words", "cost"])
        for r in rows:
            for rd in readers:
                k = rd.lower()
                if r[f"{k}_alignment"] != "1:1":
                    cw.writerow([r["folio"], r["line_id"], r["box_index"], r["it_word"], rd, r[f"{k}_alignment"],
                                 " ".join(r[f"{k}_words"]), r[f"{k}_cost"]])
    return path
