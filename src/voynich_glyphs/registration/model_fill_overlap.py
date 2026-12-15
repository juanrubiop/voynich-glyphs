"""Validate a word crossing displaced fitted rectangles on a separately inspected ring track."""

from __future__ import annotations

import math


def reviewed_ring_boxes(rule, baseline, box):
    """IDs exempt from overlap rejection, only inside the reviewed interval on the same scan.

    Every corner must be longitudinally between the adjacent word centres, and the proposed
    centre must be on the physical writing track. Empty means the usual overlap check applies.
    """
    if any(r["it_locus_id"] == rule["locus_id"] for r in rule["crossed_boxes"]):
        raise ValueError("reviewed overlap must cross different transcription loci")
    if any(r["it_locus_id"] != rule["locus_id"] for r in rule["anchors"]):
        raise ValueError("reviewed interval needs two neighbouring words on the target track")
    refs = {r["box_index"]: r for r in baseline}
    for ref in [*rule["crossed_boxes"], *rule["anchors"]]:
        row = refs.get(ref["box_index"])
        if row is None or (row["s1_image_id"], row["it_locus_id"], row["it_word_index"]) != (
                rule["s1_image_id"], ref["it_locus_id"], ref["it_word_index"]):
            raise ValueError(f'{rule["locus_id"]}: reviewed neighbouring box differs from pinned identity')
    first, last = rule["anchors"]
    ax, ay = first["ink_center"]
    bx, by = last["ink_center"]
    dx, dy = bx - ax, by - ay
    length = math.hypot(dx, dy)
    if length <= 0 or rule["max_track_distance_px"] <= 0:
        raise ValueError("invalid reviewed ring interval")
    for x in (box[0], box[2]):
        for y in (box[1], box[3]):
            t = ((x - ax)*dx + (y - ay)*dy) / length**2
            if not 0 < t < 1:
                return set()
    cx, cy = (box[0] + box[2])/2, (box[1] + box[3])/2
    distance = abs((cx-ax)*dy - (cy-ay)*dx) / length
    if distance > rule["max_track_distance_px"]:
        return set()
    return {r["box_index"] for r in rule["crossed_boxes"]}
