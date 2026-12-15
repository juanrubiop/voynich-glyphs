"""Place only the individual unboxed tokens identified by the v2 gap diagnosis.

    python -m voynich_glyphs.registration.model_fill --config configs/model_fill_source.yaml
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import logging
import math
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from statistics import median

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from voynich_glyphs.config import Config
from voynich_glyphs.coverage.llm import Judge
from voynich_glyphs.images import load_s1
from voynich_glyphs.registration.model_boxes import _check_plan_home
from voynich_glyphs.registration.model_geometry import Box, Tile, iou
from voynich_glyphs.registration.model_fill_overlap import reviewed_ring_boxes
from voynich_glyphs.registration.model_placement import _annotate, _targets_text, collect_placements
from voynich_glyphs.registration.model_tables import Target, load_targets, make_page, write_page
from voynich_glyphs.sources.http import sha256_file
from voynich_glyphs.words.build import reviewed_indices

log = logging.getLogger(__name__)


def _rect(row):
    return row["x"], row["y"], row["x"] + row["w"], row["y"] + row["h"]


def _overlap(a, b):
    """Fraction of the smaller rectangle already claimed, including full containment."""
    area = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return area / smaller if smaller > 0 else 0.


def _anchors(baseline, l2, reader, rules=()):
    indexed = defaultdict(set)
    l1 = {r["box_index"]: r for r in baseline}
    for r in baseline:
        src = r.get("source_reader") or "IT"
        position = r.get("source_word_index") if r.get("source_reader") else r["it_word_index"]
        locus = r["line_id"] if r.get("source_reader") else r["it_locus_id"]
        if position is None or locus is None:
            continue
        direct = [position] if reader == src else []
        for i in reviewed_indices(rules, locus, src, position, reader, direct):
            indexed[locus].add((i, r["box_index"]))
    if reader == "IT":
        return indexed
    for row in l2:
        r = l1.get(row["box_index"])
        if r is None:
            continue
        # A relinked rectangle cannot anchor the old L2 reader assignment.
        if (row["it_locus_id"], row["it_word_index"]) != (r["it_locus_id"], r["it_word_index"]):
            continue
        src = r.get("source_reader")
        if src:
            if src == reader or row["line_id"] != r["line_id"]:
                continue
            if src != "IT" and r["source_word_index"] not in row[src.lower() + "_word_indices"]:
                continue
        prefix = reader.lower()
        locus, indices = row[prefix + "_locus_id"], row[prefix + "_word_indices"]
        if rules and locus is not None:
            src = r.get("source_reader") or "IT"
            source_index = r["source_word_index"] if r.get("source_reader") else r["it_word_index"]
            indices = reviewed_indices(rules, locus, src, source_index, reader, indices)
        for i in indices:
            if locus is not None:
                indexed[locus].add((i, row["box_index"]))
    return indexed


def _bounds(points, grow_x, grow_y, region):
    return (max(region[0], math.floor(min(p[0] for p in points) - grow_x)),
            max(region[1], math.floor(min(p[1] for p in points) - grow_y)),
            min(region[2], math.ceil(max(p[2] for p in points) + grow_x)),
            min(region[3], math.ceil(max(p[3] for p in points) + grow_y)))


def _neighbours(target, anchors):
    i = target.word_index
    if any(n == i for n, _ in anchors):
        raise ValueError(f"{target.reader} {target.locus_id}/{i} already has a linked baseline box")
    before = max((n for n, _ in anchors if n < i), default=None)
    after = min((n for n, _ in anchors if n > i), default=None)
    return [(n, k) for n, k in anchors if n in (before, after)]


def _search_region(cfg, folio, width, height, existing):
    frac = cfg["model_boxes"]["page_regions"].get(folio)
    if frac is not None:
        a, b, c, d = frac
        if not (0 <= a < c <= 1 and 0 <= b < d <= 1):
            raise ValueError(f"invalid search region for {folio}")
        return round(a * width), round(b * height), round(c * width), round(d * height)
    frame = (0, 0, width, height)
    image_id = cfg.page(folio)["s1_image_id"]
    shared = sum(p["s1_image_id"] == image_id for p in cfg["pilot"]) > 1
    if shared:
        if not existing:
            raise ValueError(f"{folio}: specify a page_region for an unboxed leaf on a shared S1 canvas")
        pad = cfg["model_fill"]["context_heights"] * median(r[3] - r[1] for r in existing.values())
        return _bounds(existing.values(), pad, pad, frame)
    return frame


@dataclass(frozen=True)
class SearchView:
    tile: Tile
    width: int
    height: int

    @classmethod
    def create(cls, tile, limit):
        width, height = tile[2] - tile[0], tile[3] - tile[1]
        scale = min(1., limit / max(width, height))
        return cls(tile, max(1, round(width * scale)), max(1, round(height * scale)))

    def s1_box(self, local: Box) -> Box:
        x0, y0, x1, y1 = self.tile
        sx, sy = (x1 - x0) / self.width, (y1 - y0) / self.height
        return x0 + local[0] * sx, y0 + local[1] * sy, x0 + local[2] * sx, y0 + local[3] * sy

    def local(self, box):
        x0, y0, x1, y1 = self.tile
        sx, sy = self.width / (x1 - x0), self.height / (y1 - y0)
        return tuple(round((v - o) * s) for v, o, s in
                     zip(box, (x0, y0, x0, y0), (sx, sy, sx, sy)))

    def render(self, rgb, existing):
        x0, y0, x1, y1 = self.tile
        crop = Image.fromarray(rgb[y0:y1, x0:x1]).resize((self.width, self.height), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(crop)
        for rect in existing.values():
            if _overlap(self.tile, rect) > 0:
                draw.rectangle(self.local(rect), outline="deepskyblue")
        return np.asarray(crop)


@dataclass(frozen=True)
class LeftTurn:
    """Display a side-facing ring sector horizontally. Rotations use half-open pixel corners."""
    native: SearchView

    @property
    def tile(self):
        return self.native.tile

    @property
    def width(self):
        return self.native.height

    @property
    def height(self):
        return self.native.width

    def render(self, rgb, existing):
        return np.rot90(self.native.render(rgb, existing))

    def local(self, box):
        x, y, xx, yy = self.native.local(box)
        return y, self.height - xx, yy, self.height - x

    def s1_box(self, local):
        x, y, xx, yy = local
        return self.native.s1_box((self.height - yy, x, self.height - y, xx))


def _search_views(targets, baseline, l2, existing, region, p, groups, width, height, rules=()):
    """Bracket gaps by their immediate neighbours within the same reading and locus.

    A locus without any anchors uses a single shared leaf view. Consecutive missing tokens between
    the same anchors also share a view, including before the first or after the final linked token.
    """
    readers = {t.reader for t in targets}
    indexed = {reader: _anchors(baseline, l2, reader, rules) for reader in readers}
    by_anchor = defaultdict(list)
    for t in targets:
        pairs = tuple(sorted(_neighbours(t, indexed[t.reader][t.locus_id])))
        search = region
        forced = [g for g in groups if g.get("use_with_anchors")]
        if not pairs or forced:
            # Previously inspected diagram sectors and paragraph blocks provide a native crop even
            # when the entire locus was missing from L1. Never select by reading alone.
            locus = int(t.locus_id.rsplit(".", 1)[1])
            eligible = [g for g in (forced if pairs else groups) if any(lo <= locus <= hi for lo, hi in g["loci"])
                        and ("word_range" not in g or g["word_range"][0] <= t.word_index <= g["word_range"][1])]
            # A reviewed single-locus window can disambiguate a legacy block of many labels.
            eligible = [g for g in eligible if g.get("exclusive")] or eligible
            if eligible:
                included = False
                for g in eligible:
                    a, b, c, d = g["region"]
                    tile = _bounds([(width*a, height*b, width*c, height*d)], 0, 0, region)
                    if tile[0] < tile[2] and tile[1] < tile[3]:
                        key = pairs, tile, bool(g.get("turn_left")), True
                        if t not in by_anchor[key]:
                            by_anchor[key].append(t)
                        included = True
                if included:
                    continue
            if not pairs and t.locus_type.startswith("P"):
                # The two adjacent paragraph lines bound the missing line even if none of its
                # words has a box. A diagram label can be anywhere, so leave those on the leaf.
                neighbour_boxes = []
                for n in (locus - 1, locus + 1):
                    next_locus = t.locus_id.rsplit(".", 1)[0] + "." + str(n)
                    boxes = [existing[k] for _, k in indexed[t.reader][next_locus]]
                    if not boxes:
                        break
                    neighbour_boxes.extend(boxes)
                else:
                    pad = p["context_heights"] * median(b[3] - b[1] for b in neighbour_boxes)
                    search = _bounds(neighbour_boxes, pad, pad, region)
        if search[2] <= search[0] or search[3] <= search[1]:
            search = region
        by_anchor[pairs, search, False, False].append(t)
    views = []
    for (pairs, tile, turn_left, focused), words in by_anchor.items():
        if pairs and not focused:
            boxes = [existing[k] for _, k in pairs]
            pad = p["context_heights"] * median(b[3] - b[1] for b in boxes)
            span = max(abs(t.word_index - i) for t in words for i, _ in pairs)
            one_side = len({i for i, _ in pairs}) == 1
            reach = span * median(b[2] - b[0] for b in boxes) if one_side else 0
            tile = _bounds(boxes, pad + reach, pad + reach, region)
            if tile[2] <= tile[0] or tile[3] <= tile[1]:
                tile = region
        view = SearchView.create(tile, p["max_search_dimension"])
        views.append((LeftTurn(view) if turn_left else view, words, pairs))
    return views


def _jobs(rgb, folio, region, views, existing, all_words, hints, cfg, repeats):
    p = cfg["model_boxes"]
    x0, y0, x1, y1 = region
    overview = Image.fromarray(rgb[y0:y1, x0:x1]).resize(
        (p["overview_width"], max(1, round((y1-y0)/(x1-x0)*p["overview_width"]))), Image.Resampling.LANCZOS)
    uv = None
    locator = cfg["model_fill"].get("uv_locators", {}).get(folio)
    for view, words, pairs in views:
        display = rgb
        hint = []
        if locator and all(t.locus_id == locator["locus_id"] for t in words):
            from voynich_glyphs.registration.model_fill_uv import locator_rgb, uv_locator
            if uv is None:
                uv = uv_locator(cfg, folio, rgb.shape[:2], locator)
            display = locator_rgb(*uv, view.tile, locator["display_percentiles"])
            band_label = locator.get("band_label", "UV")
            hint.append(f"The large image is a registered {band_label} photograph of this exact S1 crop. "
                        "Use its displayed pixel rulers. The thumbnail shows the native colour scan.")

        for g in cfg["model_fill"].get("locus_regions", {}).get(folio, []):
            loci = {int(word.locus_id.rsplit(".", 1)[1]) for word in words}
            if all(any(lo <= n <= hi for lo, hi in g["loci"]) for n in loci):
                hint.append(g["hint"])
        for reader, locus in dict.fromkeys((w.reader, w.locus_id) for w in words):
            line = [t for t in all_words if (t.reader, t.locus_id) == (reader, locus)]
            text = " ".join(f"[{w.word_index}]{w.text}" for w in line)
            hint.append(f"{reader} {locus} full line (brackets = position): {text}")
        for i, k in pairs:
            hint.append(f"Already boxed neighbour at line position [{i}]: shown at {view.local(existing[k])}.")
        for word in words:
            if hints.get(_target_key(word)):
                hint.append(f"ID {word.index}: {hints[_target_key(word)]}")
        identities = " ".join(f"{w.index}=position[{w.word_index}]" for w in words)
        reviewed = any((folio, t.reader, t.locus_id, t.word_index) ==
                       (r["frame"], r["reader"], r["locus_id"], r["word_index"])
                       for r in cfg["model_fill"].get("reviewed_ring_overlap", []) for t in words)
        guidance = ("Use the unmarked image of the inspected sector. Two boxes for a different ring were "
                    "displaced across the target; the true word is identifiable by both neighbours. "
                    if reviewed else
                    "Thin blue outlines mark existing word boxes. Locate only missing visible words outside "
                    "those boxes. ")
        prompt = (f"{p['prompt']}\n\nPhysical leaf {folio}. Large image is {view.width} by {view.height}. "
                  f"{guidance}Read the surrounding line to distinguish repetitions. Return pixel coordinates "
                  "relative to the LARGE image exactly as displayed; omit uncertain or damaged words.\n"
                  + "\n".join(hint) + "\nRequested numeric IDs and their line positions: " + identities
                  + "\nRequested words:\n" + _targets_text(words))
        image = _annotate(view.render(display, {} if reviewed else existing), view.tile, region, overview, p)
        for r in range(repeats):
            yield (0, 0, view.width, view.height), prompt, image, {t.index for t in words}, r, view


def _between_anchors(box, pairs, existing, context_heights):
    """Check a horizontal paragraph gap against bracketing ink, allowing interline curvature."""
    if len(pairs) != 2 or pairs[0][0] == pairs[1][0]:
        return True
    left, right = [existing[k] for _, k in sorted(pairs)]
    lx, ly = (left[0] + left[2]) / 2, (left[1] + left[3]) / 2
    rx, ry = (right[0] + right[2]) / 2, (right[1] + right[3]) / 2
    if rx <= lx:
        return True
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    t = (x - lx) / (rx - lx)
    height = median((left[3] - left[1], right[3] - right[1]))
    return 0 < t < 1 and abs(y - (ly + t * (ry - ly))) <= context_heights * height


def conflicting_targets(placed, threshold):
    """Withhold both identities when one supplemental word contains too much of another."""
    items = list(placed.items())
    conflicts = {}
    for j, (i, first) in enumerate(items):
        for k, other in items[j+1:]:
            share, stage = max((_overlap(first.raw, other.raw), "raw"),
                               (_overlap(first.refined, other.refined), "refined"))
            if share >= threshold:
                for a, b in [(i, k), (k, i)]:
                    if a not in conflicts or share > conflicts[a][1]:
                        conflicts[a] = (b, share, stage)
    return conflicts


def _target_key(t: Target):
    return t.reader, t.locus_id, t.word_index


def _reviewed_frame_search(frame, targets, rules, hints):
    """Keep visually identified fragments on their own photograph of a split folio."""
    indexed = {(r["reader"], r["locus_id"], r["word_index"]): r for r in rules}
    if len(indexed) != len(rules):
        raise ValueError("A reviewed split-folio word must identify exactly one physical frame")
    excluded, windows = set(), []
    hints = dict(hints)
    for t in targets:
        key = _target_key(t)
        if key not in indexed:
            continue
        rule = indexed[key]
        if frame != rule["frame"]:
            excluded.add(t.index)
            continue
        locus = int(t.locus_id.rsplit(".", 1)[1])
        windows.append(dict(loci=[(locus, locus)], word_range=(t.word_index, t.word_index),
                            region=rule["region"], use_with_anchors=True))
        hints[key] = " ".join(filter(None, (hints.get(key), rule["hint"])))
    return excluded, windows, hints


def run_page(cfg, frame, hints, paths, judge):
    keys = set(hints)
    logical = cfg.page(frame).get("transcription_folio", frame)
    context = load_targets(cfg, logical, reader_loci={(rd, locus) for rd, locus, _ in keys})
    targets = [t for t in context if _target_key(t) in keys]
    if {_target_key(t) for t in targets} != keys or len(targets) != len(keys):
        raise ValueError(f"{frame}: target indices do not identify unique transcription words")
    filt = [("folio", "=", frame)]
    baseline = pq.read_table(paths["baseline_boxes"], filters=filt).to_pylist()
    baseline = [r for r in baseline if r["w"] > 0 and r["h"] > 0]
    existing = {r["box_index"]: _rect(r) for r in baseline}
    l2 = pq.read_table(paths["baseline_words"], filters=filt).to_pylist()
    if any(r["s1_image_id"] != cfg.page(frame)["s1_image_id"] for r in baseline):
        raise ValueError(f"{frame}: baseline geometry has a different S1 frame")
    rgb = load_s1(cfg, frame)
    h, w = rgb.shape[:2]
    region = _search_region(cfg, frame, w, h, existing)
    f = cfg["model_fill"]
    excluded, split_windows, hints = _reviewed_frame_search(frame, targets, f.get("reviewed_frame_words", []), hints)
    groups = [*cfg["model_boxes"].get("locus_regions", {}).get(frame, []),
              *f.get("locus_regions", {}).get(frame, []), *split_windows]
    search_targets = [t for t in targets if t.index not in excluded]
    views = _search_views(search_targets, baseline, l2, existing, region, f, groups, w, h,
                          cfg["words"].get("reviewed_links", ()))
    repeats = judge.m["repeats"]
    log.info("%s: %d targets in %d views (%d calls)", frame, len(targets), len(views), len(views)*repeats)
    records = {t.index: dict(frame=frame, reader=t.reader, locus_id=t.locus_id, word_index=t.word_index,
                             raw=None, raw_overlap=None, raw_neighbour=None, refined=None, refined_overlap=None,
                             refined_neighbour=None, ink_ratio=None, reviewed_ring_boxes=None, blocking_box=None,
                             blocking_overlap=None, blocking_target=None, config_hash=cfg.hash) for t in targets}
    reasons = {k: "model returned no valid position" for k in records}
    reasons.update(dict.fromkeys(excluded, "reviewed word on other physical frame"))

    brackets = {t.index: pairs for _, words, pairs in views for t in words if t.locus_type.startswith("P")}

    rings = {t.index: r for t in targets for r in f.get("reviewed_ring_overlap", [])
             if (frame, *_target_key(t)) == (r["frame"], r["reader"], r["locus_id"], r["word_index"])}

    def overlap_ok(k, box, stage):
        overlaps = [(i, _overlap(box, rect)) for i, rect in existing.items()]
        neighbour, overlap = max(overlaps, key=lambda v: v[1], default=(None, 0))
        records[k].update({stage: box, stage + "_overlap": overlap,
                           stage + "_neighbour": neighbour if overlap else None})
        permitted = reviewed_ring_boxes(rings[k], baseline, box) if k in rings else set()
        if k in rings and not permitted:
            reasons[k] = stage + " outside reviewed ring interval"
            return False
        if permitted:
            records[k]["reviewed_ring_boxes"] = sorted(permitted)
        blocked, share = max(((i, s) for i, s in overlaps if i not in permitted),
                             key=lambda pair: pair[1], default=(None, 0.))
        if share >= f["max_existing_overlap"]:
            records[k].update(blocking_box=blocked, blocking_overlap=share)
            reasons[k] = stage + " overlaps existing box"
            return False
        if not _between_anchors(box, brackets.get(k, ()), existing, f["context_heights"]):
            reasons[k] = stage + " outside bracketing paragraph words"
            return False
        return True

    jobs = _jobs(rgb, frame, region, views, existing, context, hints, cfg, repeats)
    ties = {k: list(existing).index(r["prefer_over_box"]) for k, r in rings.items()}
    skip = {k for k, rule in rings.items() if not rule["attach_orphans"]}
    placed = collect_placements(rgb, frame, cfg, judge, jobs, len(views)*repeats, reasons=reasons,
                                accept_raw=lambda k, box: overlap_ok(k, box, "raw"), existing=tuple(existing.values()),
                                prefer_over=ties, skip_attach=skip)
    placed = {k: p for k, p in placed.items() if overlap_ok(k, p.refined, "refined")}
    for k in set(rings).intersection(placed):
        pos = placed[k]
        if iou(pos.raw, pos.refined) < rings[k]["min_snap_iou"]:
            reasons[k] = "exclusive ink snap lost reviewed ring word extent"
            del placed[k]
    page = make_page(cfg, frame, rgb, targets, placed, judge.label)
    for row in page.box_rows:
        k, ratio = row["box_index"], row["coverage_word"]
        records[k]["ink_ratio"] = ratio
        if ratio >= f["min_ink_ratio"]:
            reasons[k] = "placed"
        else:
            reasons[k] = "insufficient inside/ring ink ratio"
            del placed[k]
    if len(placed) != len(page.box_rows):
        page = make_page(cfg, frame, rgb, targets, placed, judge.label)
    retry = f.get("reviewed_conflicts", {}).get(frame)
    if retry:
        from voynich_glyphs.registration.model_fill_retry import retry_conflict
        extra = retry_conflict(cfg, frame, retry, rgb, existing, l2, targets, placed, judge, records, reasons,
                               baseline=baseline)
        if extra:
            placed.update(extra)
            page = make_page(cfg, frame, rgb, targets, placed, judge.label)
    collisions = conflicting_targets(placed, f["max_existing_overlap"])
    for k, (other, share, stage) in collisions.items():
        del placed[k]
        records[k].update(blocking_target=other, blocking_overlap=share)
        reasons[k] = f"{stage} overlaps another placement"
    if collisions:
        page = make_page(cfg, frame, rgb, targets, placed, judge.label)
    return page, records, reasons, targets, placed, existing


def publish(cfg, result, conflicts, model):
    page, records, reasons, targets, placed, existing = result
    frame = page.folio
    removed = [t.index for t in targets if t.index in placed and _target_key(t) in conflicts]
    if removed:
        for i in removed:
            del placed[i]
            reasons[i] = "conflicting placement in two physical frames"
        page = make_page(cfg, frame, load_s1(cfg, frame), targets, placed, model)
    page.page_row["box_source"] = "model_fill"
    scale = cfg["registration"]["qa"]["overlay_scale"]
    for rect in existing.values():
        x, y, xx, yy = [round(v * scale) for v in rect]
        cv2.rectangle(page.overlay, (x, y), (xx, yy), (255, 190, 0), 1)
    write_page(cfg, page)
    out = cfg.path_of("qa") / "model_fill"
    out.mkdir(parents=True, exist_ok=True)
    file = out / (frame + ".csv")
    temp = file.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=[*next(iter(records.values())), "result"])
        writer.writeheader()
        writer.writerows(dict(row, result=reasons[k]) for k, row in records.items())
    temp.replace(file)
    log.info("%s: placed %d/%d missing targets", frame, len(placed), len(targets))


def read_inventory(path):
    pages = defaultdict(dict)
    with path.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            key = row["reader"], row["locus_id"], int(row["word_index"])
            if key in pages[row["frame"]]:
                raise ValueError(f"repeated target in {row['frame']}: {key}")
            pages[row["frame"]][key] = row.get("hint") or ""
    return pages


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--folios", nargs="+", help="optional subset of physical frames in the inventory")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = Config.load(args.config)
    f = cfg["model_fill"]
    paths = {k: cfg.root / f[k] for k in ("targets", "baseline_boxes", "baseline_words")}
    for k, path in paths.items():
        if sha256_file(path) != f["sha256"][k]:
            raise ValueError(f"{path}: SHA-256 differs from the {k} pin")
    pages = read_inventory(paths["targets"])
    if pages.keys() - set(cfg.pilot_folios):
        raise ValueError("unconfigured physical frames in target inventory")
    frames = list(dict.fromkeys(args.folios or [f for f in cfg.pilot_folios if f in pages]))
    if set(frames) - pages.keys():
        ap.error("requested a physical frame without diagnosed targets")
    if not 0 < f["max_existing_overlap"] <= 1 or min(f["context_heights"], f["max_search_dimension"],
                                                     f["min_ink_ratio"]) <= 0:
        raise ValueError("invalid placement validation or search parameters")
    with placement_lock(cfg.path_of("processed")):
        place_frames(cfg, paths, pages, frames)
    return 0


@contextmanager
def placement_lock(output_dir):
    """Serialize plan-backed placement runs, including publishers resuming from the same cache."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / ".placement.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def place_frames(cfg, paths, pages, frames):
    _check_plan_home()
    judge = Judge(cfg["model_boxes"]["judge"], cfg.root)
    # Both f101v photographs show fragments of the same transcription. Every run that requests
    # either frame must check its sibling before publishing possibly duplicated word identities.
    groups = defaultdict(list)
    for frame in pages:
        groups[cfg.page(frame).get("transcription_folio", frame)].append(frame)
    selected = dict.fromkeys(cfg.page(f).get("transcription_folio", f) for f in frames)
    for logical in selected:
        seen, conflicts, results = set(), set(), []
        for frame in groups[logical]:
            result = run_page(cfg, frame, pages[frame], paths, judge)
            _, _, _, targets, placed, _ = result
            identities = {_target_key(t) for t in targets if t.index in placed}
            conflicts.update(seen & identities)
            seen.update(identities)
            results.append(result)
        for result in results:
            publish(cfg, result, conflicts, judge.label)


if __name__ == "__main__":
    raise SystemExit(main())
