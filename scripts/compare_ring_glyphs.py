"""Compare L2, L5 and L6 proxies in two processed output directories.

    python scripts/compare_ring_glyphs.py --before BEFORE --after AFTER --per-folio

Each directory holds l2/, l5/ and l6/. Use --shared-words when both runs use the
same L2 table. The default groups are the study config's ten target folios and
three horizontal controls. Supply --targets and --controls to select other groups.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.config import Config


def rows(path, folios, columns, filters=()):
    for folio in folios:
        table = pq.read_table(path, columns=columns, filters=[("folio", "=", folio), *filters])
        yield from table.to_pylist()


def enclosed_ink_loop(unit):
    mask = rle.decode(unit["rle"], (unit["region_h"], unit["region_w"]))
    # The border joins the exterior. With 8-connected ink, a hole is a separate
    # 4-connected white component in addition to the exterior and label zero.
    count, _ = cv2.connectedComponents((~np.pad(mask, 1)).astype(np.uint8), connectivity=4)
    return count > 2


def rate(numerator, denominator):
    return f"{numerator}/{denominator} ({numerator / denominator:.2%})" if denominator else "0/0"


def summarize(root, shared_words, folios, readers):
    n_boxes = 0
    one = Counter()
    kinds = [f"{r.lower()}_alignment" for r in readers]
    for word in rows(shared_words or root / "l2/words.parquet", folios, kinds):
        n_boxes += 1
        one.update(r for r, k in zip(readers, kinds) if word[k] == "1:1")
    per_reader = [("method", "in", readers)]
    aligned = Counter(
        word["method"] for word in rows(root / "l5/words.parquet", folios, ["method", "status"], per_reader)
        if word["status"] in {"aligned", "aligned_merged"}
    )

    costs, areas = [], []
    units = root / "l5/units.parquet"
    for unit in rows(units, folios, ["method", "cost", "area"], per_reader):
        costs.append(unit["cost"])
        if unit["method"] == "RF":
            areas.append(unit["area"])

    agree = positions = 0
    for word in rows(root / "l6/words.parquet", folios, ["n_a", "n_same_family"], [("method_b", "=", "all")]):
        agree += word["n_same_family"]
        positions += word["n_a"]

    loops = n_a1 = 0
    for unit in rows(units, folios, ["rle", "region_w", "region_h"], [("method", "=", "RF"), ("label", "=", "A1")]):
        loops += enclosed_ink_loop(unit)
        n_a1 += 1

    return [
        ", ".join(rate(one[r], n_boxes) for r in readers),
        ", ".join(rate(aligned[r], n_boxes) for r in readers),
        rate(agree, positions),
        f"{np.mean(costs):.5f} ({len(costs)})" if costs else "—",
        ", ".join(f"{n:.1f}" for n in np.percentile(areas, [10, 50, 90])) + f" ({len(areas)})" if areas else "—",
        rate(loops, n_a1),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=Path("configs/manuscript_rings.yaml"))
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--shared-words", type=Path, help="Path to the common L2 words.parquet")
    parser.add_argument("--targets", nargs="+", help="Target folios, defaulting to all non-control folios")
    parser.add_argument("--controls", nargs="*", help="Horizontal controls, defaulting to f1r, f8v and f33v")
    parser.add_argument("--per-folio", action="store_true", help="Also print each selected folio")
    args = parser.parse_args()
    cfg = Config.load(args.config)
    readers = cfg["glyphs"]["readers"]
    folios = cfg.pilot_folios
    controls = args.controls if args.controls is not None else [f for f in ("f1r", "f8v", "f33v") if f in folios]
    targets = args.targets or [f for f in folios if f not in controls]
    selected = targets + controls
    if len(set(selected)) != len(selected) or set(selected) - set(folios):
        parser.error("Choose disjoint folios from the config, each appearing once.")
    if "RF" not in readers or cfg["glyphs"]["units"] != "sta":
        parser.error("RF in STA units is required for the A1 loop proxy.")

    print(f"Reader columns list {' / '.join(readers)} in order. Rates show counts and denominators.")
    print(f"L5 alignment includes aligned merge members. L6 counts {readers[0]} positions with matching "
          "geometry and family from all readers.")
    print()
    print("| Group | Run | L2 1:1 / boxes | L5 aligned / boxes | L6 all agree / positions | "
          "Mean reader-unit cost (n) | RF ink area p10, median, p90 in px² (n) | RF A1 with a hole / RF A1 |")
    print("|---|---|---|---|---|---|---|---|")
    groups = [("targets", targets), ("controls", controls)]
    if args.per_folio:
        groups.extend((f, [f]) for f in selected)
    for name, pages in groups:
        if pages:
            for phase, root in (("before", args.before), ("after", args.after)):
                values = summarize(root, args.shared_words, pages, readers)
                print("| " + " | ".join([name, phase, *values]) + " |")


if __name__ == "__main__":
    main()
