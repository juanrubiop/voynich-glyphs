"""Fit additional reader cuts to S1 extents while respecting the reviewed owners of ink."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.glyphs.faint import _records
from voynich_glyphs.glyphs.faint_box import _edges, _page_map
from voynich_glyphs.glyphs.faint_filter import cut_fingerprint
from voynich_glyphs.glyphs.run import WordTask, unit_record
from voynich_glyphs.glyphs.segment import Model, align, build, seg_mask
from voynich_glyphs.schema import load_schema


def load_model(cfg, baseline):
    g = cfg["glyphs"]
    previous = json.loads((baseline.path_of("glyphs") / "run.json").read_text())
    return Model(previous["final_relative_widths"], g["width_sigma"], g["cut_weight"], g["link_weight"], 0.0, {})


def page_claims(baseline, folio):
    """All existing word hypotheses, free writing and archived components in a physical S1 frame."""
    directory = baseline.path_of("processed") / "l10_reviewed"
    region = ["region_x0", "region_y0", "region_w", "region_h", "rle"]
    limits = ["x_min", "x_max", "y_min", "y_max"]
    rows = []
    for name, columns in (
        ("units", ["word_id", "method", *limits]),
        ("free_units", limits),
        ("excluded_pieces", []),
    ):
        records = pq.read_table(
            directory / f"{name}.parquet", columns=[*region, *columns], filters=[("folio", "=", folio)]
        ).to_pylist()
        if name == "excluded_pieces":
            for r in records:
                x, y = r["region_x0"], r["region_y0"]
                r.update(x_min=x, y_min=y, x_max=x + r["region_w"], y_max=y + r["region_h"])
        rows.extend(r for r in records if r["x_min"] is not None)
    return rows


def foreign_mask(rows, word_id, bounds):
    """Union masks of all other owners inside the proposed extent, in native coordinates."""
    x0, y0, x1, y1 = bounds
    result = np.zeros((y1 - y0, x1 - x0), bool)
    for r in rows:
        if (
            r.get("word_id") == word_id
            or r["x_max"] <= x0
            or r["x_min"] >= x1
            or r["y_max"] <= y0
            or r["y_min"] >= y1
        ):
            continue
        x, y, w, h = (r["region_" + k] for k in ("x0", "y0", "w", "h"))
        l, t, right, bottom = max(x0, x), max(y0, y), min(x + w, x1), min(y + h, y1)
        if l < right and t < bottom:
            ink = rle.decode(r["rle"], (h, w))
            result[t - y0 : bottom - y0, l - x0 : right - x0] |= ink[t - y : bottom - y, l - x : right - x]
    return result


def unclaimed_components(binary, foreign, p):
    """Subtract claimed ink, discarding small remnants of heavily claimed components."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8))
    counts = np.bincount(labels[~foreign], minlength=n)
    retained = counts >= stats[:, cv2.CC_STAT_AREA] * p["min_unclaimed_fraction"]
    retained[0] = False
    remaining = retained[labels] & ~foreign
    _, labels, stats, _ = cv2.connectedComponentsWithStats(remaining.astype(np.uint8))
    retained = stats[:, cv2.CC_STAT_AREA] >= p["min_component_px"]
    retained[0] = False
    return retained[labels]


def plausible_cuts(graph, fit, p):
    previous = None
    dx, dy = graph.axis
    for i, j in zip(fit.cuts, fit.cuts[1:]):
        mask = seg_mask(graph, i, j)
        ys, xs = np.nonzero(mask)
        if len(ys) < p["min_unit_px"]:
            return False
        along, across = xs * dx + ys * dy, ys * dx - xs * dy
        lo, hi, centre = along.min(), along.max() + 1, along.mean()
        if hi - lo < p["min_unit_width"] or np.ptp(across) + 1 < p["min_unit_height"]:
            return False
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        if stats[1:, cv2.CC_STAT_AREA].max() < len(xs) * p["min_largest_component_fraction"]:
            return False
        if previous is not None:
            start, end, mid = previous
            if centre <= mid or min(hi, end) - max(lo, start) > p["max_unit_overlap"] * min(hi - lo, end - start):
                return False
        previous = lo, hi, centre
    return True


def dominant_initial(mask, p):
    """Separate an oversized initial by the position of its stem at the writing line."""
    _, cc, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if len(stats) < 3:
        return None
    which = 1 + np.argmax(stats[1:, cv2.CC_STAT_HEIGHT])
    x, y, w, h, _ = stats[which]
    if h < p["min_window_height_share"] * mask.shape[0] or w < p["min_window_width_share"] * mask.shape[1]:
        return None
    ys, xs = np.nonzero(cc == which)
    stem = np.median(xs[ys >= y + h * p["stem_below_fraction"]])
    if stem > p["max_stem_window_fraction"] * mask.shape[1]:
        return None
    # The long crossbar is part of the initial. A separate illustration can sit on its left.
    keep = np.zeros(len(stats), bool)
    for i, (cx, cy, cw, ch, _) in enumerate(stats[1:], 1):
        keep[i] = i != which and cx + cw / 2 > stem and cy + ch > y + h * p["stem_below_fraction"]
    return cc == which, keep[cc]


def nearby_pair(mask, shape, p):
    """Select two substantial adjacent bodies closest to the centre of a short registered word."""
    h, w = shape
    _, cc, stats, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    components = sorted(
        (
            i
            for i, (x, y, cw, ch, pixels) in enumerate(stats)
            if i
            and pixels >= p["min_area"]
            and cw >= p["min_width"]
            and ch >= p["min_height"]
            and x > 0
            and y > 0
            and x + cw < w
            and y + ch < h
            and abs(centres[i, 1] - h / 2) < p["max_centre_y_fraction"] * h
        ),
        key=lambda i: centres[i, 0],
    )
    pairs = []
    for a, b in zip(components, components[1:]):
        left, right = stats[a], stats[b]
        gap = right[0] - left[0] - left[2]
        if (
            gap < 0
            or gap >= p["max_gap_heights"] * max(left[3], right[3])
            or abs(left[1] + left[3] - right[1] - right[3]) > p["max_base_offset"] * max(left[3], right[3])
        ):
            continue
        mid = (centres[a, 0] + centres[b, 0]) / 2
        pairs.append((abs(mid - w / 2), a, b))
    if not pairs:
        return None
    distance, a, b = min(pairs)
    if distance > p["max_centre_x_fraction"] * w:
        return None
    return np.isin(cc, [a, b])


def fit_extent(cfg, word, bounds, prob, foreign, sequences, model, *, axis=(1.0, 0.0), variant="located"):
    """Build ordinary L4 pruned edges then fit full STA sequences with the saved L5 widths."""
    x0, y0, x1, y1 = bounds
    p = cfg["last_word_cuts"]
    errors = dict.fromkeys(sequences, "insufficient unclaimed ink in extent")
    units, edges = [], {}
    if not (0 <= x0 < x1 <= prob.shape[1] and 0 <= y0 < y1 <= prob.shape[0]):
        raise ValueError(f"{word['word_id']}: extent outside S1")
    if (x1 - x0) * (y1 - y0) > p["max_window_px"]:
        return [], [], dict.fromkeys(sequences, "extent too large to isolate word")
    if foreign.shape != (y1 - y0, x1 - x0):
        raise ValueError(f"{word['word_id']}: foreign mask does not match S1 extent")
    pending = dict(sequences)
    thresholds = p["gallows"]["thresholds"] if variant == "paragraph_initial_gallows" else p["thresholds"]
    if variant in ("label_extent", "ring_extent"):
        thresholds = p["diagram"]["thresholds"]
    for threshold in thresholds:
        if not pending:
            break
        binary = prob[y0:y1, x0:x1] >= threshold
        mask = unclaimed_components(binary, foreign, p)
        if not mask.any():
            if (binary & foreign).sum() >= p["min_unit_px"]:
                errors.update(dict.fromkeys(pending, "ink claimed by a neighbouring word, free unit or archive"))
            continue
        if variant == "two_nearby_components":
            mask = nearby_pair(mask, mask.shape, p["short_pair"])
            if mask is None:
                continue
        initial = None
        if variant == "paragraph_initial_gallows":
            parts = dominant_initial(mask, p["gallows"])
            if parts is None:
                continue
            initial_mask, mask = parts
            initial_edges = _edges(cfg, word, (x0, y0, initial_mask), threshold, variant=variant)
            initial = build(word["word_id"], x0, y0, initial_mask, initial_edges, axis)
            if initial is None or not mask.any():
                continue
            initial.mode = "last_word_extent"
        rows = _edges(cfg, word, (x0, y0, mask), threshold, variant=variant)
        if not rows or len(rows) > p["max_graph_edges"]:
            errors.update(dict.fromkeys(pending, "no tractable pruned graph in extent"))
            continue
        graph = build(word["word_id"], x0, y0, mask, rows, axis)
        graph.mode = "last_word_extent"
        for rd, (labels, indices, kind) in list(pending.items()):
            if variant == "two_nearby_components" and len(labels) != 2:
                continue
            if initial is not None:
                if len(labels) < 2 or labels[0][0] not in p["gallows"]["families"]:
                    continue
                labels, indices = labels[1:], indices[1:]
            task = WordTask(word, [graph], {rd: (labels, indices, kind)})
            fit = align(graph, labels, model, cfg["glyphs"]["align"])
            if fit is None or fit.total > p["max_mean_cost"] * len(labels) or not plausible_cuts(graph, fit, p):
                errors[rd] = "unclaimed strokes do not support the complete reader sequence"
                continue
            if variant == "two_nearby_components":
                # The two labels must exhaust the two complete components separately.
                _, cc = cv2.connectedComponents(mask.astype(np.uint8))
                if any(len(np.unique(cc[seg_mask(graph, i, j)])) != 1 for i, j in zip(fit.cuts, fit.cuts[1:])):
                    continue
            us, _ = _records(
                task,
                rd,
                graph,
                fit,
                variant,
                dict(source="S1", threshold=threshold, version=cfg.layer_version("l5"), chash=cfg.hash),
            )
            if initial is not None:
                first_labels, first_indices, _ = sequences[rd]
                first = unit_record(
                    word["word_id"],
                    word["folio"],
                    initial,
                    rd,
                    0,
                    initial.mask,
                    first_labels[0],
                    first_indices[0],
                    None,
                    initial.edge_ids,
                    [],
                    source="S1",
                    threshold=threshold,
                    version=cfg.layer_version("l5"),
                    chash=cfg.hash,
                )
                for u in us:
                    u["position"] += 1
                us.insert(0, first)
                edges.update({e["edge_id"]: e for e in initial_edges})
            fp = cut_fingerprint(us)
            for u in us:
                u.update(
                    locus_id=word[rd.lower() + "_locus_id"],
                    hypothesis_source=variant,
                    cut_fingerprint=fp,
                    unit_id=hashlib.sha256(f"{fp}|{rd}|{u['position']}".encode()).hexdigest()[:16],
                )
            units.extend(us)
            used = {eid for u in us for eid in u["edge_ids"]}
            edges.update({r["edge_id"]: r for r in rows if r["edge_id"] in used})
            errors[rd] = "candidate"
            del pending[rd]
    return units, list(edges.values()), errors


def _bounds(rect, shape):
    x, y, right, bottom = rect
    x0, y0 = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
    x1, y1 = min(shape[1], int(np.ceil(right))), min(shape[0], int(np.ceil(bottom)))
    return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None


def candidate_extents(word, neighbours, anchors, shape, p):
    """Use immediately preceding and following reader-owned boxes on measurable paragraph lines."""
    x, y, w, h = (word["box_" + k] for k in ("x", "y", "w", "h"))
    left = neighbours.get(word["order_in_line"] - 1)
    right = neighbours.get(word["order_in_line"] + 1)
    l = anchors.get(left["word_id"]) if left else None
    r = anchors.get(right["word_id"]) if right else None
    if word["order_in_line"] == 0 and r:
        pad = p["box_pad_height"] * h
        bottom = r[3] + p["gallows"]["lower_margin_height"] * h
        if y < bottom < y + h and x < r[0]:
            yield "paragraph_initial_gallows", _bounds((x - pad, y - pad, min(x + w + pad, r[0]), bottom), shape)
    if l and r:
        # Keep the median vertical centre shared by both anchors. A gallows on either side
        # can span several lines, so its full vertical range cannot set the word height.
        cy0, cy1 = (l[1] + l[3]) / 2, (r[1] + r[3]) / 2
        height = np.median([h, l[3] - l[1], r[3] - r[1]])
        span = r[0] - l[2]
        if (
            0 < span <= p["bracket_max_span_gain"] * w
            and l[2] - w < x + w / 2 < r[0] + w
            and abs(cy0 - cy1) <= p["bracket_vertical_gap_heights"] * height
        ):
            cy = (cy0 + cy1) / 2
            half = (0.5 + p["bracket_pad_height"]) * height
            yield "bracketed_neighbours", _bounds((l[2], cy - half, r[0], cy + half), shape)
    pad = p["box_pad_height"] * h
    yield "registered_extent", _bounds((x - pad, y - pad, x + w + pad, y + h + pad), shape)


def diagram_extent(word, neighbours, shape, p):
    """Offer one direction from ring order or the long side of a horizontal label."""
    x, y, w, h = (word["box_" + k] for k in ("x", "y", "w", "h"))
    axis = (1.0, 0.0)
    variant = "label_extent"
    if word["locus_type"] == "Cc":
        previous = neighbours.get(word["order_in_line"] - 1, word)
        following = neighbours.get(word["order_in_line"] + 1, word)
        diff = np.array(
            [
                following["box_" + k]
                + following["box_" + size] / 2
                - previous["box_" + k]
                - previous["box_" + size] / 2
                for k, size in (("x", "w"), ("y", "h"))
            ]
        )
        length = np.linalg.norm(diff)
        if length == 0:
            return []
        axis = tuple(diff / length)
        variant = "ring_extent"
    pad = p["diagram"]["pad_short_side"] * min(h, w)
    return [(variant, _bounds((x - pad, y - pad, x + w + pad, y + h + pad), shape), axis)]


def input_rows(cfg, baseline):
    directory = baseline.path_of("processed")
    with (directory / "comparison_l10/missing_words.csv").open() as fh:
        inventory = {
            (r["reader"], r["locus_id"], int(r["word_index"]))
            for r in csv.DictReader(fh)
            if r["build"] == cfg["last_words"]["source_build"]
        }
    words = pq.read_table(baseline.path_of("words") / "words.parquet").to_pylist()
    trans = {
        (r["reader"], r["locus_id"], r["word_index"]): r["sta_glyphs"]
        for r in pq.read_table(
            baseline.path_of("transcriptions") / "words.parquet",
            columns=["reader", "locus_id", "word_index", "sta_glyphs"],
        ).to_pylist()
    }
    by_page, links = defaultdict(list), defaultdict(set)
    for w in words:
        by_page[w["folio"]].append(w)
        for rd in cfg["glyphs"]["readers"]:
            for i in w[rd.lower() + "_word_indices"]:
                key = rd, w[rd.lower() + "_locus_id"], i
                if key in inventory:
                    links[key].add(w["word_id"])
    return by_page, trans, links


def _fit_page(cfg, baseline, folio, words, trans, links, model):
    p = cfg["last_word_cuts"]
    readers = cfg["glyphs"]["readers"]
    boxes = defaultdict(dict)
    todo, audit = {}, {}
    for w in words:
        boxes[w["line_id"]][w["order_in_line"]] = w
        sequences = {}
        for rd in readers:
            locus = w[rd.lower() + "_locus_id"]
            idxs = w[rd.lower() + "_word_indices"]
            keys = [(rd, locus, i) for i in idxs]
            gaps = [k for k in keys if k in links]
            if not gaps:
                continue
            if len(keys) != len(gaps) or any(len(links[k]) != 1 for k in gaps):
                audit.update(dict.fromkeys(gaps, "shared reader link spans multiple boxes or covered words"))
            elif (
                w["locus_type"] not in p["paragraph_types"]
                and w["locus_type"] != "Cc"
                and not (
                    str(w["locus_type"]).startswith("L")
                    and w["box_w"] >= p["diagram"]["min_label_aspect"] * w["box_h"]
                )
            ):
                audit.update(
                    dict.fromkeys(gaps, "word extent or reading direction unresolved on non-paragraph line")
                )
            else:
                labels = [lb for key in keys for lb in trans[key]]
                indices = [key[2] for key in keys for _ in trans[key]]
                if labels:
                    sequences[rd] = labels, indices, w[rd.lower() + "_alignment"]
                audit.update(dict.fromkeys(keys, "empty reader sequence"))
        if sequences:
            todo[w["word_id"]] = (w, sequences)
    if not todo:
        return [], [], audit
    claims = page_claims(baseline, folio)
    ext = defaultdict(list)
    for row in claims:
        if row.get("method") in readers:
            ext[row["word_id"]].append(row)
    anchors = {
        wid: (
            min(u["x_min"] for u in us),
            min(u["y_min"] for u in us),
            max(u["x_max"] for u in us),
            max(u["y_max"] for u in us),
        )
        for wid, us in ext.items()
    }
    prob = _page_map(baseline.path_of("ink"), folio)
    proposals, edges = [], []
    for wid, (w, seqs) in todo.items():
        pending = dict(seqs)
        neighbours = boxes[w["line_id"]]
        if w["locus_type"] in p["paragraph_types"]:
            extents = [
                (variant, bounds, (1.0, 0.0))
                for variant, bounds in candidate_extents(w, neighbours, anchors, prob.shape, p)
            ]
        else:
            extents = diagram_extent(w, neighbours, prob.shape, p)
        if w["locus_type"] in p["paragraph_types"] and any(len(s[0]) == 2 for s in pending.values()):
            x, y, width, height = (w["box_" + k] for k in ("x", "y", "w", "h"))
            xp, yp = (p["short_pair"][k] * height for k in ("x_pad_heights", "y_pad_heights"))
            pair_extent = _bounds((x - xp, y - yp, x + width + xp, y + height + yp), prob.shape)
            extents.insert(0, ("two_nearby_components", pair_extent, (1.0, 0.0)))
        for variant, bounds, axis in extents:
            if not bounds or not pending:
                continue
            if (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]) > p["max_window_px"]:
                continue
            foreign = foreign_mask(claims, wid, bounds)
            us, es, reasons = fit_extent(cfg, w, bounds, prob, foreign, pending, model, axis=axis, variant=variant)
            for rd, reason in reasons.items():
                for i in set(pending[rd][1]):
                    audit[rd, w[rd.lower() + "_locus_id"], i] = reason
            for u in us:
                pending.pop(u["method"], None)
            proposals.extend(us)
            edges.extend(es)
    return proposals, edges, audit


def _schema(cfg):
    directory = cfg.path_of("schemas")
    base, _ = load_schema(directory / "l5_units.v1.json")
    provenance, _ = load_schema(directory / "last_word_provenance.v1.json")
    return pa.schema([*base, *provenance], metadata={"schema_name": "last_word_units", "schema_version": "1"})


def select_cuts(units, accepted):
    groups = defaultdict(list)
    for u in units:
        if u["cut_fingerprint"] in accepted:
            groups[u["folio"], u["word_id"]].append(u)
    # Readers of one word may share masks. Reviewed candidates on different physical
    # boxes must never publish a competing attribution of the same pixels.
    published = []
    for (folio, wid), group in groups.items():
        others = [u for u in published if u["folio"] == folio]
        for u in group:
            x, y, w, h = (u["region_" + k] for k in ("x0", "y0", "w", "h"))
            ink = rle.decode(u["rle"], (h, w))
            if (ink & foreign_mask(others, wid, (x, y, x + w, y + h))).any():
                raise ValueError(f"{wid}: reviewed cuts overlap another new word")
        published.extend(group)
    return published


def donor_prefix(cfg, baseline, words, trans, links, select):
    """Transfer an individually reviewed prefix when two baseline readers use identical S1 pixels."""
    wid, rd, donors = select["word_id"], select["reader"], select["donors"]
    (word,) = [w for w in words if w["word_id"] == wid]
    locus = word[rd.lower() + "_locus_id"]
    (idx,) = word[rd.lower() + "_word_indices"]
    key = rd, locus, idx
    if key not in links or wid not in links[key] or len(trans[key]) <= 1:
        raise ValueError(f"{wid}: reviewed donor does not belong to a missing multi-sign word")
    source = baseline.path_of("processed") / cfg["last_words"]["source_build"]
    rows = pq.read_table(
        source / "units.parquet", filters=[("word_id", "=", wid), ("method", "in", donors)]
    ).to_pylist()
    if sorted(r["method"] for r in rows) != sorted(donors) or len(set(donors)) < 2:
        raise ValueError(f"{wid}: each independent donor must cover exactly one sign")
    fp = select["fingerprint"]
    for row in rows:
        if (
            row["position"] != 0
            or row["label"] != trans[key][0]
            or row["recovered_px"]
            or cut_fingerprint([row]) != fp
        ):
            raise ValueError(f"{wid}: donor mask, sign or source changed")
    original = rows[0]
    x, y, w, h = (original["region_" + k] for k in ("x0", "y0", "w", "h"))
    foreign = foreign_mask(page_claims(baseline, word["folio"]), wid, (x, y, x + w, y + h))
    if (rle.decode(original["rle"], (h, w)) & foreign).any():
        raise ValueError(f"{wid}: reviewed donor overlaps another owner")
    unit = {k: v for k, v in original.items() if k not in ("recover_config_hash", "recovered_px")}
    unit_id = hashlib.sha256(f"{fp}|{rd}|0".encode()).hexdigest()[:16]
    unit.update(
        method=rd,
        unit_id=unit_id,
        reader_word_index=idx,
        locus_id=locus,
        position=0,
        hypothesis_source="reviewed_same_box_reader_prefix",
        config_hash=cfg.hash,
        cut_fingerprint=fp,
    )
    evidence = [
        dict(
            config_hash=cfg.hash,
            unit_id=unit_id,
            donor_unit_id=r["unit_id"],
            donor_reader=r["method"],
            donor_config_hash=r["config_hash"],
            donor_recover_hash=r["recover_config_hash"],
            edge_source="v3_l4",
            assigned_position=0,
            expected_units=len(trans[key]),
        )
        for r in sorted(rows, key=lambda row: row["method"])
    ]
    return key, unit, evidence


def run(cfg, folios):
    from voynich_glyphs.schema import write_parquet

    baseline = Config.load(cfg.root / cfg["last_words"]["source_config"])
    by_page, trans, links = input_rows(cfg, baseline)
    full_catalogue = not folios
    model = load_model(cfg, baseline)
    destination = cfg.path_of("processed") / "cuts"
    if folios:
        destination = destination / "subsets" / "_".join(folios)
    else:
        folios = list(by_page)
    destination.mkdir(parents=True, exist_ok=True)
    units, paths, audit = [], {}, {}
    for f in folios:
        if f not in by_page:
            continue
        us, es, decisions = _fit_page(cfg, baseline, f, by_page[f], trans, links, model)
        units.extend(us)
        paths.update((e["edge_id"], e) for e in es)
        audit.update(decisions)
    p = cfg["last_word_cuts"]
    accepted = set(p["accepted_fingerprints"])
    donor_rows = []
    partial = set()
    for entry in p.get("reviewed_donor_prefixes", []):
        folio = entry["folio"]
        if folio not in folios:
            continue
        key, unit, evidence = donor_prefix(cfg, baseline, by_page[folio], trans, links, entry)
        if any((u["method"], u["locus_id"], u["reader_word_index"]) == key for u in units):
            raise ValueError(f"{key}: reviewed prefix conflicts with a full proposal")
        units.append(unit)
        accepted.add(entry["fingerprint"])
        donor_rows.extend(evidence)
        partial.add(key)
    if full_catalogue:
        absent = accepted - {u["cut_fingerprint"] for u in units}
        if absent:
            raise ValueError(f"reviewed cuts no longer reproduce: {sorted(absent)}")
    kept = select_cuts(units, accepted)
    keys = {(u["method"], u["locus_id"], u["reader_word_index"]) for u in kept}
    for key in audit:
        if key in keys:
            audit[key] = (
                "accepted partial prefix; remaining positions unresolved" if key in partial else "accepted"
            )
        elif audit[key] == "candidate":
            audit[key] = "extent or cut unsupported on visual review"
    edges = {
        eid for u in kept if u["hypothesis_source"] != "reviewed_same_box_reader_prefix" for eid in u["edge_ids"]
    }
    schema = _schema(cfg)
    write_parquet(units, schema, destination / "proposals.parquet", group_by="folio")
    write_parquet(kept, schema, destination / "units.parquet", group_by="folio")
    write_parquet(
        [paths[eid] for eid in sorted(edges)],
        load_schema(cfg.path_of("schemas") / "faint_box_edges.v1.json")[0],
        destination / "edges.parquet",
        group_by="folio",
    )
    with (destination / "donors.csv").open("w") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "config_hash",
                "unit_id",
                "donor_unit_id",
                "donor_reader",
                "donor_config_hash",
                "donor_recover_hash",
                "edge_source",
                "assigned_position",
                "expected_units",
            ],
        )
        writer.writeheader()
        writer.writerows(donor_rows)
    build_hash = cfg.hash
    with (destination / "decisions.csv").open("w") as fh:
        writer = csv.writer(fh)
        writer.writerow(["reader", "locus_id", "word_index", "reason", "config_hash"])
        writer.writerows([*key, reason, build_hash] for key, reason in sorted(audit.items()))
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--folios", nargs="+")
    args = parser.parse_args()
    print(run(Config.load(args.config), args.folios))
