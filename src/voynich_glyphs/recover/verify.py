"""Verify whole-folio S1 pixel conservation across all saved L10 glyph hypotheses."""

import argparse
import json
from collections import Counter

import numpy as np
import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.recover.attach import Part, part_hash
from voynich_glyphs.recover.comparison import MaskIndex, checked_pieces
from voynich_glyphs.recover.run import recover_hash


def page_counts(before, after, archive, sources):
    """Rasterise every hypothesis in a single S1 frame so that coincident glyphs count once."""
    tables = [*before, *after, archive]
    width = max([0] + [int((t.x + t.w).max()) for t in tables if len(t.x)]
                + [p.x0 + p.mask.shape[1] for p in sources])
    height = max([0] + [int((t.y + t.h).max()) for t in tables if len(t.y)]
                 + [p.y0 + p.mask.shape[0] for p in sources])

    def union(indices):
        canvas = np.zeros((height, width), bool)
        for t in indices:
            for x, y, w, h, encoded in zip(t.x, t.y, t.w, t.h, t.encoded, strict=True):
                canvas[y:y + h, x:x + w] |= rle.decode(encoded.as_py(), (h, w))
        return canvas

    old, new, excluded = union(before), union(after), union([archive])
    l9 = np.zeros_like(old)
    for p in sources:
        h, w = p.mask.shape
        l9[p.y0:p.y0 + h, p.x0:p.x0 + w] |= p.mask
    return union_counts(old, new, excluded, l9)


def union_counts(old, new, excluded, l9):
    """Compare co-registered whole-page boolean unions of saved masks."""
    ordinary = old & ~l9
    return {"before": int(old.sum()), "after": int(new.sum()), "archive": int(excluded.sum()),
            "before_outside_archive": int((old & ~excluded).sum()),
            "ordinary_before": int(ordinary.sum()), "ordinary_lost": int((ordinary & ~new).sum()),
            "lost": int((old & ~(new | excluded)).sum()), "archive_in_glyphs": int((new & excluded).sum()),
            "l9_missing": int((l9 & ~(new | excluded)).sum()), "archive_outside_l9": int((excluded & ~l9).sum())}


def verify(cfg, rc):
    root = cfg.path_of("processed")
    before, after = root / rc["comparison_dir"], root / rc["output_dir"]
    pieces = checked_pieces(cfg, rc, before, after)
    sources = [d / name for d in (before, after) for name in ("units.parquet", "free_units.parquet")]
    archived = after / "excluded_pieces.parquet"
    folios = set(cfg.pilot_folios) | set(pieces)
    for path in [*sources, archived]:
        folios.update(pq.read_table(path, columns=["folio"])["folio"].unique().to_pylist())
    totals = Counter()
    failures = {}
    for folio in sorted(folios):
        old_words, old_free, new_words, new_free = [MaskIndex(path, folio) for path in sources]
        counts = page_counts([old_words, old_free], [new_words, new_free], MaskIndex(archived, folio),
                             pieces.get(folio, []))
        totals.update(counts)
        missing = {k: counts[k] for k in ("lost", "ordinary_lost", "archive_in_glyphs", "l9_missing",
                                          "archive_outside_l9") if counts[k]}
        if missing:
            failures[folio] = missing
    return {"folios": len(folios), "pixels": dict(totals), "failures": failures}


def _restoration_key(row):
    return tuple(row[k] for k in ("folio", "cand_id", "word_id", "part_hash"))


def _restoration_rows(path, *, routes=False):
    rows = pq.read_table(path, filters=[("reason", "=", "restored_writing")] if routes else None).to_pylist()
    result = {}
    for row in rows:
        key = _restoration_key(row)
        if key in result:
            raise ValueError(f"{path}: duplicate mask {key}")
        result[key] = row
    return result


def verify_restorations(cfg, rc, archive_rc):
    """Compare selections with saved vote-only masks and the restored candidate's free units."""
    root = cfg.path_of("processed")
    before, after = root / archive_rc["output_dir"], root / rc["output_dir"]
    for directory, recover in ((before, archive_rc), (after, rc)):
        run = json.loads((directory / "run.json").read_text())
        if (run["config_hash"], run["recover_config_hash"]) != (cfg.hash, recover_hash(recover)):
            raise ValueError(f"{directory}: saved build and supplied configs differ")
    selected = {_restoration_key(r) for r in rc["attachment_review"]["restore_drawings"]}
    original = _restoration_rows(before / "excluded_pieces.parquet")
    remaining = _restoration_rows(after / "excluded_pieces.parquet")
    restored = _restoration_rows(after / "attachment_routes.parquet", routes=True)
    if not selected <= original.keys() or restored.keys() != selected or remaining.keys() != original.keys() - selected:
        raise ValueError("Selected masks, restored routes and remaining archive do not partition the original archive")

    pixels = 0
    for key, source in original.items():
        target = restored[key] if key in selected else remaining[key]
        fields = ("votes", "region_x0", "region_y0", "region_w", "region_h", "rle", "n_px")
        if source["reason"] != "drawing" or any(source[f] != target[f] for f in fields):
            raise ValueError(f"{key}: saved drawing mask or votes changed")
        mask = rle.decode(source["rle"], (source["region_h"], source["region_w"]))
        part = Part(source["word_id"], source["cand_id"], source["region_x0"], source["region_y0"], mask)
        if part_hash(part) != source["part_hash"] or int(mask.sum()) != source["n_px"]:
            raise ValueError(f"{key}: archived S1 pixels differ from the fingerprint or area")
        if key in selected:
            if (target["route"], target["recipient"], target["reader_px"], target["free_px"]) != (
                    "free", None, 0, source["n_px"]):
                raise ValueError(f"{key}: restored route does not assign the whole mask to free writing")
            for method in ("cc", "cc_projection"):
                free = MaskIndex(after / "free_units.parquet", source["folio"], [method], cand_id=part.cand_id)
                if not np.array_equal(free.covers(part), mask):
                    raise ValueError(f"{key}: archived pixels missing from this candidate's {method} free units")
            pixels += source["n_px"]
        elif target["reason"] != "drawing":
            raise ValueError(f"{key}: remaining archive reason changed")
    return {"restored_parts": len(restored), "restored_pixels": pixels, "remaining_parts": len(remaining),
            "remaining_pixels": sum(row["n_px"] for row in remaining.values())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--recover", required=True, help="reviewed recover config with comparison_dir and output_dir")
    parser.add_argument("--archive-recover", help="vote-only recover config for checking a selective restoration")
    args = parser.parse_args(argv)
    cfg, rc = Config.load(args.config), Config.load(args.recover).data
    result = verify(cfg, rc)
    if args.archive_recover:
        result["restoration"] = verify_restorations(cfg, rc, Config.load(args.archive_recover).data)
    print(json.dumps(result, indent=2))
    return int(bool(result["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
