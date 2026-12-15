"""Apply a visual rejection to an exact set of proposed cuts in S1 coordinates."""

from __future__ import annotations

import hashlib
from collections import defaultdict

import numpy as np

from voynich_glyphs import rle
from voynich_glyphs.config import canonical_json


def cut_fingerprint(units):
    """Hash ordered, box-owned unit masks independently of reader, labels and region padding."""
    geometry = []
    for u in sorted(units, key=lambda row: (row["word_id"], row["position"])):
        mask = rle.decode(u["rle"], (u["region_h"], u["region_w"]))
        ys, xs = np.nonzero(mask)
        if not len(xs):
            raise ValueError(f"{u['word_id']}: proposed cut has no pixels")
        x, y = int(xs.min()), int(ys.min())
        tight = mask[y:ys.max() + 1, x:xs.max() + 1]
        geometry.append([u["word_id"], u["position"], u["region_x0"] + x, u["region_y0"] + y,
                         list(tight.shape), rle.encode(tight)])
    if not geometry:
        raise ValueError("An empty proposal has no cut fingerprint")
    return hashlib.sha256(canonical_json(geometry).encode()).hexdigest()


def apply_cut_review(cfg, units, words, audit, loci):
    """Veto complete reader tasks if a box's ordered masks match a reviewed rejection.

    Inputs are the new proposals only. ``loci[(word_id, reader)]`` gives (locus_id, indices),
    including for merge members with no assigned glyph. A linked set of boxes and reader
    identities shares the result, so vetoing one member cannot leave a partial split or merge.
    """
    policy = {}
    for entry in cfg["faint"].get("review_rejections", []):
        fp, reason = entry["fingerprint"], entry["reason"]
        if fp in policy:
            raise ValueError(f"Duplicate cut rejection: {fp}")
        policy[fp] = reason
    if not policy:
        return units, words, audit, []

    groups = defaultdict(list)
    for u in units:
        groups[u["word_id"], u["method"]].append(u)
    box_keys, boxes_for = {}, defaultdict(set)
    for w in words:
        box = w["word_id"], w["method"]
        locus, indices = loci[box]
        keys = {(w["method"], locus, i) for i in indices}
        box_keys[box] = keys
        for key in keys:
            boxes_for[key].add(box)

    # Propagate each exact visual judgment inside its reader's task. Distinct cuts on
    # another reader of the same physical box can still survive the review.
    blocked = defaultdict(set)
    for box, group in groups.items():
        fp = cut_fingerprint(group)
        if fp not in policy:
            continue
        pending = [box]
        while pending:
            member = pending.pop()
            if fp in blocked[member]:
                continue
            blocked[member].add(fp)
            for key in box_keys[member]:
                pending.extend(boxes_for[key])

    rejected_keys = defaultdict(set)
    for box, fingerprints in blocked.items():
        for key in box_keys[box]:
            rejected_keys[key].update(fingerprints)
    decisions = []
    for row in audit:
        key = row["reader"], row["locus_id"], row["word_index"]
        if row["status"] == "rescued" and key in rejected_keys:
            fingerprints = sorted(rejected_keys[key])
            row = dict(row, status="missing", reason="visual_rejection", review_fingerprints=fingerprints,
                       review_reasons=[policy[fp] for fp in fingerprints])
        decisions.append(row)
    kept, rejected = [], []
    for u in units:
        target = rejected if (u["word_id"], u["method"]) in blocked else kept
        target.append(u)
    kept_words = [w for w in words if (w["word_id"], w["method"]) not in blocked]
    return kept, kept_words, decisions, rejected
