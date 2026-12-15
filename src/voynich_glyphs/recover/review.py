"""Route exact L11-reviewed S1 masks while retaining every proposed pixel."""

from __future__ import annotations

import hashlib
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

import numpy as np
import pyarrow.parquet as pq

from voynich_glyphs.config import REPO_ROOT, Config, deep_merge
from voynich_glyphs.recover.attach import Box, Part, Piece, _eligible, part_hash
from voynich_glyphs.wordink import RingBand

log = logging.getLogger(__name__)


@dataclass
class RoutedPart:
    part: Part                      # before review, including original word_id
    folio: str
    part_hash: str                  # hash of this run's pixels, even for a stale check
    reason: str                     # qualifying vote reason or why the proposal stayed
    votes: list[str]
    check: dict | None              # original L11 evidence, including its own hash
    route: str = "kept"
    recipient: str | None = None    # word_id after review, if any


@dataclass
class ReviewResult:
    routes: list[RoutedPart]
    metadata: dict


def review_policy(review: dict) -> dict:
    """Resolve legacy opt-in configs against the same explicit policy used for the side build."""
    if "min_votes" not in review or "min_cross_line_core_share" not in review.get("reassign", {}):
        defaults = Config.load(REPO_ROOT / "configs/recover_reviewed.yaml")["attachment_review"]
        review = deep_merge(defaults, review)
    votes = review["min_votes"]
    if set(votes) != {"word_ink", "drawing", "folio_number", "other", "unsure"}:
        raise ValueError("attachment_review.min_votes must specify one count per L11 vote reason")
    if any(type(n) is not int or n < 1 for n in votes.values()):
        raise ValueError("attachment_review.min_votes requires positive integer counts")
    if any(votes[k] <= votes["word_ink"] for k in votes if k != "word_ink"):
        raise ValueError("Moving a proposed part must require more votes than keeping it")
    limits = review["reassign"]
    if any(not np.isfinite(limits[k]) or limits[k] < 0 for k in ("max_distance_body", "min_lead_body")):
        raise ValueError("Reassignment distances must be finite and nonnegative")
    if not 0 < limits["min_cross_line_core_share"] <= 1:
        raise ValueError("Reassignment min_cross_line_core_share must be in (0, 1]")
    return review


def _evidence(cfg, path):
    with path.open("rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
        fh.seek(0)
        rows = pq.read_table(fh).to_pylist()
    decisions = {}
    pipeline_hash = cfg.hash
    for row in rows:
        if row["config_hash"] != pipeline_hash:
            raise ValueError(f"{path}: L11 attachment checks belong to another pipeline config")
        key = (row["folio"], row["cand_id"], row["word_id"])
        if key in decisions:
            raise ValueError(f"{path}: duplicate L11 attachment check for {key}")
        decisions[key] = row
    return decisions, digest


def _reason(check, fingerprint, thresholds):
    if check is None:
        return "unreviewed"
    if check["part_hash"] != fingerprint:
        return "stale"
    counts = Counter(check.get("votes") or [])
    passed = [reason for reason, need in thresholds.items() if counts[reason] >= need]
    return passed[0] if len(passed) == 1 else "insufficient_votes"


def _restore_drawings(requested, grouped):
    """Mark owner-selected archive entries for free-unit extraction before routing."""
    if not isinstance(requested, list):
        raise ValueError("attachment_review.restore_drawings must be a list of excluded_pieces entries")
    if not requested:
        return
    parts = {(r.folio, r.part.cand_id, r.part.word_id): r for siblings in grouped.values() for r in siblings}
    for row in requested:
        fields = ("folio", "cand_id", "word_id", "part_hash")
        if not isinstance(row, dict) or not all(isinstance(row.get(k), str) and row[k] for k in fields):
            raise ValueError("restore_drawings entries require folio, cand_id, word_id and part_hash "
                             "from excluded_pieces.parquet")
        key = (row["folio"], row["cand_id"], row["word_id"])
        part = parts.get(key)
        if part is None:
            raise ValueError(f"restore_drawings: no current proposal for {key}; check the build and recipient IDs")
        if part.part_hash != row["part_hash"]:
            raise ValueError(f"restore_drawings: mask changed for {key}; inspect the current S1 mask")
        if part.reason != "drawing":
            raise ValueError(f"restore_drawings: {key} has reason {part.reason}, expected a current drawing exclusion")
        part.reason = "restored_writing"


def _alternative(route, siblings, page, attach, limits):
    """Prefer a supported sibling, else a nearby word on a geometrically plausible line.

    Test the actual rejected part against the candidate's band and score distances using
    every foreground pixel. A tie, an ambiguous distance or a distant word leaves it free.
    """
    boxes, body = page
    pt = route.part
    source = next((b for b in boxes if b.word_id == pt.word_id), None)
    if source is None or body <= 0:
        return None
    # A previous part may supply positive evidence for the same piece on another line.
    # Do not give more ink to a proposed recipient without that evidence.
    confirmed = {r.part.word_id for r in siblings if r.reason == "word_ink"}
    original = {r.part.word_id for r in siblings}
    possible = [b for b in boxes if b.word_id in confirmed or
                (b.word_id not in original and b.line_id and (b.line_id == source.line_id or b.band is not None))]
    piece = Piece(pt.cand_id, route.folio, pt.x0, pt.y0, pt.mask)
    ys, xs = np.nonzero(pt.mask)
    # L4 fits line and ring centres to the integer S1 indices of foreground samples.
    xs, ys = xs + pt.x0, ys + pt.y0
    x, y = xs + 0.5, ys + 0.5
    supported, neighbors = [], []
    for i in _eligible(piece, possible, body, attach):
        b = possible[i]
        if b.word_id not in confirmed and b.line_id != source.line_id:
            # Crossing to another line requires direct pixel support from its fitted core.
            # L4's component-wide inclusion can admit a long stroke on a different row.
            if isinstance(b.band, RingBand):
                residual = np.hypot(xs - b.band.cx, ys - b.band.cy) - b.band.radius
            else:
                residual = ys - (b.band.a + b.band.b * xs)
            if np.mean(np.abs(residual) <= b.band.core) < limits["min_cross_line_core_share"]:
                continue
        dx = np.maximum(0, np.maximum(b.x0 - x, x - b.x1))
        dy = np.maximum(0, np.maximum(b.y0 - y, y - b.y1))
        distance = float(np.hypot(dx, dy).mean() / body)
        group = supported if b.word_id in confirmed else neighbors
        group.append((distance, b.word_id))
    for candidates in (supported, neighbors):
        if not candidates:
            continue
        candidates.sort()
        distance, wid = candidates[0]
        if distance > limits["max_distance_body"]:
            continue
        if len(candidates) > 1:
            lead = candidates[1][0] - distance
            if lead == 0 or lead < limits["min_lead_body"]:
                return None
        return wid
    return None


def apply_reviews(cfg: Config, rc: dict, by_word: dict[str, list[Part]], proposals: list[dict],
                  pages: dict[str, tuple[list[Box], float]] | None = None) -> ReviewResult | None:
    """Replace word assignments in-place; return one auditable route per original part."""
    for row in proposals:
        row.update(rejected_word_ids=[], rejected_px=0)
    if not rc.get("attachment_review", {}).get("enabled"):
        return None

    review = review_policy(rc["attachment_review"])
    checks, digest = _evidence(cfg, cfg.path_of("processed") / review["table"])
    proposed = {r["cand_id"]: r for r in proposals}
    grouped = defaultdict(list)
    for parts in by_word.values():
        for pt in parts:
            folio = proposed[pt.cand_id]["folio"]
            check = checks.get((folio, pt.cand_id, pt.word_id))
            fingerprint = part_hash(pt)
            reason = _reason(check, fingerprint, review["min_votes"])
            votes = (check.get("votes") or []) if check else []
            grouped[pt.cand_id].append(RoutedPart(pt, folio, fingerprint, reason, votes,
                                                  check, recipient=pt.word_id))

    _restore_drawings(review.get("restore_drawings", []), grouped)
    routes = []
    final = defaultdict(list)
    for cid, siblings in grouped.items():
        row = proposed[cid]
        for r in siblings:
            if r.reason in ("drawing", "folio_number"):
                r.route = "excluded_drawing" if r.reason == "drawing" else "folio_number"
                r.recipient = None
            elif r.reason == "restored_writing":
                r.route, r.recipient = "free", None
            elif r.reason in ("other", "unsure"):
                r.recipient = (_alternative(r, siblings, pages[r.folio], rc["attach"], review["reassign"])
                               if pages and r.folio in pages else None)
                r.route = "reassigned" if r.recipient is not None else "free"
            if r.route != "kept":
                row["rejected_word_ids"].append(r.part.word_id)
                row["rejected_px"] += int(r.part.mask.sum())
            if r.recipient is not None:
                final[r.recipient].append(replace(r.part, word_id=r.recipient))
            routes.append(r)
    by_word.clear()
    by_word.update(final)

    old_rejects = [r for r in routes if r.check and r.check["decision"] == "reject"]
    stale = sum(r.reason == "stale" for r in old_rejects)
    if stale:
        log.warning("Kept %d proposed parts whose geometry changed since the L11 rejection", stale)
    return ReviewResult(routes, {
        "table": str(review["table"]), "table_sha256": digest,
        "labels_config_hashes": sorted({r["labels_config_hash"] for r in checks.values()}),
        "min_votes": review["min_votes"], "reassign": review["reassign"],
        **({"restore_drawings": review["restore_drawings"]} if review.get("restore_drawings") else {}),
        "legacy_rejections": len(old_rejects),
        "rejections_removed_by_threshold": sum(r.reason == "insufficient_votes" for r in old_rejects),
        "stale_rejections": stale, "rejected_parts": sum(r.route != "kept" for r in routes),
        "routes": {name: {"parts": sum(r.route == name for r in routes),
                          "pixels": sum(int(r.part.mask.sum()) for r in routes if r.route == name)}
                   for name in ("kept", "reassigned", "free", "folio_number", "excluded_drawing")},
    })
