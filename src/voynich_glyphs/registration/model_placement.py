"""Locate indexed transcription tokens in native S1 crops, then fuse and snap them."""

from __future__ import annotations

import io
import logging
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import groupby, islice
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from voynich_glyphs.config import Config
from voynich_glyphs.coverage.llm import Judge
from voynich_glyphs.registration.ink import ink_proxy
from voynich_glyphs.registration.model_ring import RingView
from voynich_glyphs.registration.model_rotation import RotatedView
from voynich_glyphs.registration.model_paragraphs import paragraph_tiles
from voynich_glyphs.registration.model_geometry import (
    Placement, Tile, Vote, consensus, refine_boxes, unique_positions, tiles, to_page,
)

if TYPE_CHECKING:
    from voynich_glyphs.registration.model_tables import Target

log = logging.getLogger(__name__)

BOX_SCHEMA = {
    "type": "object",
    "properties": {"words": {"type": "array", "items": {
        "type": "object", "properties": {
            "id": {"type": "integer"},
            "xyxy": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
        },
        "required": ["id", "xyxy"], "additionalProperties": False,
    }}},
    "required": ["words"], "additionalProperties": False,
}


def region_tiles(width: int, height: int, region, p: dict) -> tuple[Tile, list[Tile]]:
    """Tile only the configured leaf on a shared canvas. Offsets stay in the full S1 frame."""
    a, b, c, d = region
    if not (0 <= a < c <= 1 and 0 <= b < d <= 1):
        raise ValueError(f"invalid fractional page region {region!r}")
    left, top, right, bottom = round(width * a), round(height * b), round(width * c), round(height * d)
    crops = tiles(right - left, bottom - top, p["tile_width"], p["tile_height"],
                  p["overlap_x"], p["overlap_y"])
    return ((left, top, right, bottom),
            [(left + x, top + y, left + xx, top + yy) for x, y, xx, yy in crops])


def locus_tiles(width: int, height: int, region: Tile, words: list[Target], groups: list[dict]):
    """Give each visually identified diagram or text block only its candidate transcription loci.

    Configured rectangles use full S1 fractions. Locus numbers and optional source word indices
    use inclusive ranges. Overlap between views is allowed and counts only once per repeat.
    """
    result = []
    covered = set()
    for group in groups:
        a, b, c, d = group["region"]
        tile = (round(width * a), round(height * b), round(width * c), round(height * d))
        if not (region[0] <= tile[0] < tile[2] <= region[2] and
                region[1] <= tile[1] < tile[3] <= region[3]):
            raise ValueError(f"locus region {group['region']} outside page region {region}")
        ranges = group["loci"]
        indices = group.get("word_range")
        subset = [w for w in words if any(lo <= int(w.locus_id.rsplit(".", 1)[1]) <= hi for lo, hi in ranges)
                  and (indices is None or indices[0] <= w.word_index <= indices[1])]
        if not subset:
            raise ValueError(f"locus region selects no tokens: {group}")
        covered.update(w.index for w in subset)
        result.append((tile, subset, group["hint"]))
    missing = {w.index for w in words} - covered
    if missing:
        raise ValueError(f"locus regions omit {len(missing)} targets")
    return result


def tile_image(rgb: np.ndarray, tile: Tile, region: Tile, overview: Image.Image, p: dict) -> bytes:
    """Attach rulers and a locator map outside the unscaled, unobscured crop."""
    x0, y0, x1, y1 = tile
    return _annotate(rgb[y0:y1, x0:x1], tile, region, overview, p)


def _annotate(crop, location, region, overview, p):
    x0, y0, x1, y1 = location
    h, w = crop.shape[:2]
    font = ImageFont.load_default(size=p["ruler_font_px"])
    band = round(font.getlength(str(h))) + p["ruler_font_px"]
    axis_height = p["ruler_font_px"] * 2
    composite = Image.new("RGB", (w + band + overview.width, max(h, overview.height) + axis_height), "white")
    composite.paste(Image.fromarray(crop), (0, 0))
    draw = ImageDraw.Draw(composite)
    for x in range(0, w, p["grid_px"]):
        draw.line((x, h, x, h + axis_height // 4), fill="black")
        draw.text((x, h + axis_height // 4), str(x), font=font, fill="black")
    for y in range(0, h, p["grid_px"]):
        draw.line((w, y, w + band // 8, y), fill="black")
        draw.text((w + band // 8, y), str(y), font=font, fill="black")
    ox = w + band
    composite.paste(overview, (ox, 0))
    left, top, right, bottom = region
    sx, sy = overview.width / (right - left), overview.height / (bottom - top)
    draw.rectangle((ox + (x0 - left) * sx, (y0 - top) * sy,
                    ox + (x1 - left) * sx - 1, (y1 - top) * sy - 1),
                   outline="red", width=p["map_outline_px"])
    draw.text((ox, overview.height), "Locator map", font=font, fill="black")
    stream = io.BytesIO()
    composite.save(stream, format="JPEG", quality=p["jpeg_quality"], subsampling=0)
    return stream.getvalue()


def _targets_text(words: list[Target]) -> str:
    lines = []
    for (locus_id, kind), group in groupby(words, key=lambda w: (w.locus_id, w.locus_type)):
        line = list(group)
        clock = line[0].clock_hint
        position = f", begins at {clock} on the diagram clock face" if clock else ""
        tokens = " ".join(("<-> " if word.sep_before == "drawing" else "") +
                          f"{word.index}={word.text}" for word in line)
        lines.append(f"{locus_id} ({kind}{position}): {tokens}")
    return "\n".join(lines)


def _votes(parsed: dict, tile: Tile, valid_ids: set[int], repeat: int) -> list[tuple[int, Vote]]:
    """A repeated ID in one answer is ambiguous. Drop both candidate positions."""
    proposals = parsed["words"]
    counts = Counter(item["id"] for item in proposals)
    placed = []
    for item in proposals:
        key = item["id"]
        box = to_page(tile, item["xyxy"])
        if type(key) is int and key in valid_ids and counts[key] == 1 and box is not None:
            placed.append((key, Vote(repeat, box)))
    return placed


def place_page(rgb: np.ndarray, folio: str, words: list[Target], cfg: Config,
               judge: Judge) -> dict[int, Placement]:
    if not words:
        return {}
    p = cfg["model_boxes"]
    h, w = rgb.shape[:2]
    region, crops = region_tiles(w, h, p["page_regions"].get(folio, (0, 0, 1, 1)), p)
    left, top, right, bottom = region
    overview = Image.fromarray(rgb[top:bottom, left:right]).resize(
        (p["overview_width"], max(1, round((bottom - top) / (right - left) * p["overview_width"]))),
        resample=Image.Resampling.LANCZOS)
    groups = p.get("locus_regions", {}).get(folio)
    guide = (locus_tiles(w, h, region, words, groups) if groups is not None
             else paragraph_tiles(rgb, folio, words, region, cfg))
    crop_targets = [(tile, words, "") for tile in crops] if guide is None else guide
    repeats = judge.m["repeats"]
    total = len(crop_targets) * repeats
    log.info("%s: %d words, %d views x %d repeats", folio, len(words), len(crop_targets), repeats)

    def jobs():
        for i, (tile, subset, hint) in enumerate(crop_targets):
            x0, y0, x1, y1 = tile
            transcript = _targets_text(subset)
            valid_ids = {word.index for word in subset}
            view = None
            group = groups[i] if groups else {}
            if "ring" in group:
                layout = p["ring_layout"] | group.get("ring_layout", {})
                view = RingView.from_config(group["ring"], layout, region)
                origin = layout["prompt"].format(parts=view.parts, overlap=view.overlap)
            elif "rotate_clockwise_deg" in group:
                view = RotatedView.from_degrees(tile, group["rotate_clockwise_deg"])
                origin = p["rotated_prompt"]
            if view is not None:
                rendered = view.render(rgb)
                sh, sw = rendered.shape[:2]
                prompt = (f"{p['prompt']}\n\nTarget leaf {folio}. Large crop size {sw} by {sh} pixels. "
                          f"{origin}\n{hint}\n{transcript}")
                image = _annotate(rendered, tile, region, overview, p)
                vote_tile = (0, 0, sw, sh)
            else:
                vote_tile = tile
                prompt = (f"{p['prompt']}\n\nTarget leaf {folio}. Large crop size {x1-x0} by {y1-y0} pixels. "
                          f"Crop origin in S1 is ({x0}, {y0}). Return coordinates LOCAL to the large crop. "
                          f"Each ID identifies exactly one token. Omit an ID if unsure.\n{hint}\n{transcript}")
                image = tile_image(rgb, tile, region, overview, p)
            for repeat in range(repeats):
                yield vote_tile, prompt, image, valid_ids, repeat, view

    return collect_placements(rgb, folio, cfg, judge, jobs(), total)


def collect_placements(rgb, folio, cfg, judge, stream, total, *, reasons=None, accept_raw=None, existing=(),
                       prefer_over=None, skip_attach=()):
    """Apply the same repeat quorum and native-ink refinement to full-page and sparse placement jobs."""
    p = cfg["model_boxes"]
    repeats, workers = judge.m["repeats"], judge.m["max_workers"]
    if not 1 <= p["min_repeats"] <= repeats or workers < 1 or p["call_attempts"] < 1:
        raise ValueError("invalid repeat quorum, worker count or call attempts")
    estimate = judge.est_usd(judge.b["est_input_tokens"])

    def locate(job):
        tile, prompt, image, valid_ids, repeat, view = job
        for attempt in range(p["call_attempts"]):
            # Judge raises on plan or budget limits. Retry only an unsuccessful ordinary call.
            response = judge.ask(prompt, image, BOX_SCHEMA, repeat, estimate)
            if not response["error"]:
                votes = _votes(response["parsed"], tile, valid_ids, repeat)
                if view is None:
                    return votes
                return [(key, Vote(repeat, box)) for key, vote in votes
                        if (box := view.s1_box(vote.box)) is not None]
            log.warning("%s tile %s repeat %d attempt %d: %s", folio, tile, repeat, attempt + 1,
                        response["error"])
        raise RuntimeError(f"{folio} tile {tile} repeat {repeat}: {response['error']}")

    by_word = defaultdict(list)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(locate, job) for job in islice(stream, workers)}
        completed = 0
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                for word, vote in future.result():
                    by_word[word].append(vote)
            completed += len(done)
            log.info("%s: completed %d/%d calls", folio, completed, total)
            pending.update(pool.submit(locate, job) for job in islice(stream, len(done)))
    found = {}
    for key in sorted(by_word):
        group = consensus(by_word[key], p["min_iou"], p["min_repeats"])
        if group is not None:
            if accept_raw is None or accept_raw(key, group.box):
                found[key] = group
        elif reasons is not None:
            reasons[key] = "no consistent repeat quorum"
    safe = unique_positions({key: group.box for key, group in found.items()}, p["duplicate_iou"])
    if reasons is not None:
        reasons.update((key, "duplicate consensus position") for key in found.keys() - safe)
    found = {key: group for key, group in found.items() if key in safe}
    if not found:
        return {}
    ip = cfg["registration"]["ink_proxy"]
    ink = ink_proxy(rgb, ip["channel"], ip["blackhat_kernel_px"], factor=1)
    # Existing rectangles compete for components first. Their geometry remains fixed in L1.
    rectangles = [*existing, *(group.box for group in found.values())]
    ties = {len(existing) + i: prefer_over[k] for i, k in enumerate(found) if prefer_over and k in prefer_over}
    skip = {len(existing) + i for i, k in enumerate(found) if k in skip_attach}
    refined = refine_boxes(ink, rectangles, cfg["words"]["snap"], prefer_over=ties, skip_attach=skip)[len(existing):]
    placements = {key: Placement(group.box, box, group.votes, group.iou)
                  for (key, group), box in zip(found.items(), refined) if box is not None}
    safe = unique_positions({key: pos.refined for key, pos in placements.items()}, p["duplicate_iou"])
    if reasons is not None:
        reasons.update((key, "no assigned ink") for key in found.keys() - placements.keys())
        reasons.update((key, "duplicate snapped position") for key in placements.keys() - safe)
    return {key: pos for key, pos in placements.items() if key in safe}
