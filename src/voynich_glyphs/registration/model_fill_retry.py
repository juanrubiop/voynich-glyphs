"""Re-examine an explicitly identified neighboring-box conflict in an unmarked native S1 crop."""

from __future__ import annotations

import math
from statistics import median

from PIL import Image

from voynich_glyphs.registration.ink import ink_proxy
from voynich_glyphs.registration.model_geometry import iou, refine_boxes
from voynich_glyphs.registration.model_placement import _targets_text, collect_placements, tile_image
from voynich_glyphs.registration.model_tables import make_page


def _center(r):
    return ((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)


def _line_check(r, left, right, tolerance):
    x, y = _center(r)
    ax, ay = _center(left)
    bx, by = _center(right)
    if not ax < x < bx:
        return False
    expected = ay + (by - ay) * (x - ax) / (bx - ax)
    return abs(y - expected) <= tolerance * median((left[3] - left[1], right[3] - right[1]))


def reviewed_anchors(spec, baseline, occupied, added):
    """Return each anchor's text and rectangle, using either supplemental or fitted IT geometry."""
    anchors = []
    for i in spec["anchor_indices"]:
        if i in added:
            anchors.append(added[i])
        elif spec["reader"] == "IT":
            matches = [r for r in baseline if (r["it_locus_id"], r["it_word_index"]) == (spec["locus"], i)]
            if len(matches) != 1:
                return []
            row = matches[0]
            anchors.append((row.get("box_text"), occupied[row["box_index"]]))
        else:
            return []
    return anchors


def retry_conflict(cfg, frame, spec, rgb, existing, l2, targets, placed, judge, records, reasons, *, baseline=None):
    from voynich_glyphs.registration.model_fill import _overlap

    selected = {t.word_index: t for t in targets if t.reader == spec["reader"] and t.locus_id == spec["locus"]}
    pending = [selected[i] for i in spec["word_indices"] if i in selected and selected[i].index not in placed]
    if not pending:
        return {}
    baseline = l2 if baseline is None else baseline
    added = {i: (t.text, placed[t.index].refined) for i, t in selected.items() if t.index in placed}
    anchors = reviewed_anchors(spec, baseline, existing, added)
    if len(anchors) != 2:
        return {}
    if any(not spec["anchor_indices"][0] < t.word_index < spec["anchor_indices"][1] for t in pending):
        raise ValueError(f"{frame}: requested words fall outside reviewed anchors")
    (left_text, left), (right_text, right) = anchors
    neighbor = spec["conflict_box"]
    b = next((r for r in baseline if r["box_index"] == neighbor["box_index"]), None)
    if (b is None or b["it_locus_id"] != neighbor["it_locus_id"] or b["it_word_index"] != neighbor["it_word_index"]
            or b["box_text"] != neighbor["text"] or cfg.page(frame)["s1_image_id"] != spec["s1_image_id"]):
        raise ValueError(f"{frame}: reviewed neighboring box identity differs from the pinned S1/IT record")
    neighbor_id = b["box_index"]
    p = cfg["model_boxes"]
    h, w = rgb.shape[:2]
    pad = cfg["model_fill"]["context_heights"] * median((left[3] - left[1], right[3] - right[1]))
    tile = (max(0, math.floor(left[0] - pad)), max(0, math.floor(min(left[1], right[1]) - pad)),
            min(w, math.ceil(right[2] + pad)), min(h, math.ceil(max(left[3], right[3]) + pad)))
    if tile[0] >= tile[2] or tile[1] >= tile[3]:
        raise ValueError(f"{frame}: cross-line review crop is empty")

    def local(r):
        return tuple(round(v - origin) for v, origin in zip(r, (tile[0], tile[1], tile[0], tile[1])))

    b2 = next(r for r in l2 if r["box_index"] == neighbor_id)
    snapped = b2["x"], b2["y"], b2["x"] + b2["w"], b2["y"] + b2["h"]
    location = spec.get("neighbor_location", "on the following line")
    hint = spec.get("hint", "Exclude all strokes of the following line.")
    prompt = (f"{p['prompt']}\nReturn crop-local coordinates in the large unmarked native S1 image. "
              f"Find the {spec['reader']} line {spec['locus']}, bracketed by "
              f"{left_text} at {local(left)} and {right_text} at {local(right)}. "
              f"The old box {neighbor_id} belongs to {b['it_locus_id']} position {b['it_word_index']} "
              f"({b['box_text']}) {location}. "
              f"Its fitted rectangle {local(existing[neighbor_id])} "
              f"and snapped footprint bounds {local(snapped)} extend into the target line. "
              "Inspect the visible words in their original order between the anchors. A word can cross "
              f"those old outlines where they cut into this line. {hint} "
              f"Omit uncertain identities. Requested words:\n{_targets_text(pending)}")
    overview = Image.fromarray(rgb).resize((p["overview_width"], max(1, round(h / w * p["overview_width"]))),
                                           Image.Resampling.LANCZOS)
    image = tile_image(rgb, tile, (0, 0, w, h), overview, p)
    ids = {t.index for t in pending}
    repeats = judge.m["repeats"]
    jobs = ((tile, prompt, image, ids, n, None) for n in range(repeats))
    # Keep every existing and already accepted word in the exclusive component competition,
    # including the mistakenly overextended neighboring rectangle.
    occupied = [*existing.values(), *(v.refined for v in placed.values())]
    overlap_limit = cfg["model_fill"]["max_existing_overlap"]
    for row in records.values():
        row["exclusive_resnap"] = None
        row["exclusive_resnap_iou"] = None
        row["reviewed_conflict_box"] = neighbor_id if row["word_index"] in spec["word_indices"] and (
            row["locus_id"], row["reader"]) == (spec["locus"], spec["reader"]) else None

    def valid(k, r, stage, *, record=True):
        neighbor_overlaps = [(i, _overlap(r, box)) for i, box in existing.items()]
        nearest, share = max(neighbor_overlaps, key=lambda pair: pair[1])
        if record:
            records[k].update({stage: r, stage + "_overlap": share, stage + "_neighbour": nearest if share else None})
        if not _line_check(r, left, right, spec["max_center_offset_heights"]):
            reasons[k] = stage + " outside reviewed writing line"
            return False
        if any(s >= overlap_limit for i, s in neighbor_overlaps if i != neighbor_id) or any(
                _overlap(r, v.refined) >= overlap_limit for v in placed.values()):
            reasons[k] = stage + " overlaps another word"
            return False
        return True

    neighbor_pos = list(existing).index(neighbor_id)
    pre_ties = {k: neighbor_pos for k in ids}
    found = collect_placements(rgb, frame, cfg, judge, jobs, repeats, reasons=reasons,
                               accept_raw=lambda k, r: valid(k, r, "raw"), existing=occupied, prefer_over=pre_ties)
    found = {k: v for k, v in found.items() if valid(k, v.refined, "refined")}
    ordered = [t.index for t in sorted(pending, key=lambda t: t.word_index) if t.index in found]
    if any(_center(found[a].refined)[0] >= _center(found[b].refined)[0] for a, b in zip(ordered, ordered[1:])):
        reasons.update((k, "ambiguous reading order in reviewed gap") for k in found)
        return {}
    if not found:
        return {}
    # Replay the exclusive allocation using the refined geometry that L2 will receive. Withhold
    # a box that keeps only a fragment or jumps lines when its neighbor competes for the same ink.
    ip = cfg["registration"]["ink_proxy"]
    ink = ink_proxy(rgb, ip["channel"], ip["blackhat_kernel_px"], factor=1)
    ties = {len(occupied) + i: neighbor_pos for i in range(len(found))}
    replayed = refine_boxes(ink, occupied + [v.refined for v in found.values()], cfg["words"]["snap"],
                            prefer_over=ties)[len(occupied):]
    kept = {}
    for (k, v), final in zip(found.items(), replayed):
        records[k]["exclusive_resnap"] = final
        records[k]["exclusive_resnap_iou"] = iou(v.refined, final) if final else None
        if (final and iou(v.raw, v.refined) >= spec["min_snap_iou"]
                and records[k]["exclusive_resnap_iou"] >= spec["min_snap_iou"]
                and valid(k, final, "exclusive resnap", record=False)):
            kept[k] = v
        else:
            reasons[k] = "unstable exclusive ink in reviewed gap"
    page = make_page(cfg, frame, rgb, pending, kept, judge.label)
    for row in page.box_rows:
        k, ratio = row["box_index"], row["coverage_word"]
        records[k]["ink_ratio"] = ratio
        if ratio >= cfg["model_fill"]["min_ink_ratio"]:
            reasons[k] = "placed"
        else:
            del kept[k]
            reasons[k] = "insufficient inside/ring ink ratio"
    return kept
