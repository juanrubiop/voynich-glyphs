"""Compare saved L10 glyph masks on the same L9 ink, counting each S1 pixel once per candidate."""

import json
from collections import Counter, defaultdict

import numpy as np
import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.recover.pixels import overlap_views
from voynich_glyphs.recover.run import load_pieces


class DifferentBaseline(ValueError):
    """Unreviewed L10 is absent or used a different input snapshot."""


class MaskIndex:
    """One folio's saved masks. Only decode regions intersecting a source piece."""

    def __init__(self, path, folio, methods=None, *, cand_id=None):
        filters = [("folio", "=", folio)]
        if methods is not None:
            filters.append(("method", "in", methods))
        if cand_id is not None:
            filters.append(("cand_id", "=", cand_id))
        cols = ["region_x0", "region_y0", "region_w", "region_h", "rle"]
        table = pq.read_table(path, columns=cols, filters=filters)
        self.x, self.y, self.w, self.h = (table[c].to_numpy() for c in cols[:-1])
        self.encoded = table["rle"]

    def covers(self, p):
        mask = np.zeros_like(p.mask)
        h, w = mask.shape
        hits = ((self.x < p.x0 + w) & (self.x + self.w > p.x0)
                & (self.y < p.y0 + h) & (self.y + self.h > p.y0))
        for i in np.flatnonzero(hits):
            ink = rle.decode(self.encoded[int(i)].as_py(), (self.h[i], self.w[i]))
            region, unit = overlap_views(p.x0, p.y0, mask, self.x[i], self.y[i], ink)
            region |= unit
        return mask & p.mask


def _word_count(directory):
    words = pq.read_table(directory / "words.parquet", columns=["word_id"], filters=[("recovered_px", ">", 0)])
    return len(words["word_id"].unique())


def _new_reader_pixels(directory, readers):
    """L10's original proxy, counting ink added beyond the word's initial mask."""
    units = pq.read_table(directory / "units.parquet", columns=["word_id", "method", "recovered_px"],
                          filters=[("method", "in", readers), ("recovered_px", ">", 0)])
    per_reader = units.group_by(["word_id", "method"]).aggregate([("recovered_px", "sum")])
    best = per_reader.group_by("word_id").aggregate([("recovered_px_sum", "max")])
    return sum(best["recovered_px_sum_max"].to_pylist())


def _proposals(directory):
    return sorted((r["folio"], r["cand_id"], r["n_px"], r["word_ids"]) for r in pq.read_table(
        directory / "attachments.parquet", columns=["folio", "cand_id", "n_px", "word_ids"]).to_pylist())


def checked_pieces(cfg, rc, before, after):
    """Load the common L9 source after checking the saved run and proposal provenance."""
    if not (before / "run.json").is_file():
        raise DifferentBaseline("The unreviewed L10 snapshot is unavailable.")
    old, new = (json.loads((d / "run.json").read_text()) for d in (before, after))
    if new["config_hash"] != cfg.hash:
        raise ValueError("Reviewed L10 and requested pipeline config differ")
    proposals = _proposals(after)
    if (old["config_hash"] != cfg.hash or old.get("attachment_review")
            or (old["l9_dir"], old["l9_coverage_config_hash"]) != (new["l9_dir"], new["l9_coverage_config_hash"])
            or _proposals(before) != proposals):
        raise DifferentBaseline("The saved baseline uses a different config, L9 snapshot or set of word proposals.")
    pieces = defaultdict(list)
    for pc in load_pieces(cfg, rc, cfg.root / new["l9_dir"]):
        pieces[pc.folio].append(pc)
    if sorted((p.folio, p.cand_id, int(p.mask.sum())) for page in pieces.values() for p in page) != [
            (folio, cid, area) for folio, cid, area, _ in proposals]:
        raise ValueError("Current L9 pieces differ from the saved L10 input")
    return pieces


def compare(cfg, rc, before, after):
    """Verify the on-disk results against the L9 masks, including archive and free-unit geometry."""
    pieces = checked_pieces(cfg, rc, before, after)
    before_px, after_px = Counter(), Counter()
    readers = cfg["glyphs"]["readers"]
    for folio, page in pieces.items():
        archive = MaskIndex(after / "excluded_pieces.parquet", folio)
        if len(archive.x):
            all_word_units = MaskIndex(after / "units.parquet", folio)
            all_free_units = MaskIndex(after / "free_units.parquet", folio)
        for directory, counts in ((before, before_px), (after, after_px)):
            reader = MaskIndex(directory / "units.parquet", folio, readers)
            free = MaskIndex(directory / "free_units.parquet", folio, ["cc_projection"])
            number = MaskIndex(directory / "free_units.parquet", folio, ["folio_number"])
            for pc in page:
                excluded = archive.covers(pc)
                reader_mask = reader.covers(pc)
                glyph = reader_mask | free.covers(pc) | number.covers(pc)
                counts["source"] += int(pc.mask.sum())
                counts["reader"] += int(reader_mask.sum())
                counts["units"] += int(glyph.sum())
                counts["eligible_units"] += int((glyph & ~excluded).sum())
                if directory == after:
                    counts["drawing"] += int(excluded.sum())
                    if (glyph & excluded).any() or not np.array_equal(pc.mask, glyph | excluded):
                        raise ValueError(f"{folio} {pc.cand_id}: saved glyph and drawing masks fail pixel conservation")
                    if excluded.any() and ((all_word_units.covers(pc) | all_free_units.covers(pc)) & excluded).any():
                        raise ValueError(f"{folio} {pc.cand_id}: archived drawing appears in a glyph hypothesis")
    for directory, counts in ((before, before_px), (after, after_px)):
        methods = pq.read_table(directory / "free_units.parquet", columns=["method"])["method"].to_pylist()
        counts.update(words=_word_count(directory), new_reader=_new_reader_pixels(directory, readers),
                      free_units=methods.count("cc_projection"),
                      folio_units=methods.count("folio_number"))
    return before_px, after_px


def comparison_lines(before, after):
    rows = [("Words with recovered ink", "words"), ("Newly recovered pixels in reader units (best reader per word)", "new_reader"),
            ("All L9 pixels covered by any reader unit", "reader"),
            ("Free units (cc_projection)", "free_units"), ("Folio-number units", "folio_units"),
            ("Archived drawing pixels", "drawing"), ("L9 pixels in reader, free or folio units", "units"),
            ("Same measure outside the reviewed drawing masks", "eligible_units"), ("L9 source pixels", "source")]
    return ["## Saved L10 masks before and after review", "", "| Measure | Before | After |", "|---|---:|---:|",
            *(f"| {label} | {before[key]:,} | {after[key]:,} |" for label, key in rows), "",
            "Each L9 candidate was intersected with the saved S1 masks. Overlapping readers count once. "
            "Each reviewed pixel appears in a glyph unit or the drawing archive. The penultimate row uses "
            "the same writing denominator on both sides. The best-reader measure counts additions to each word's "
            "original mask. The all-reader measure also counts source pixels already represented in a reader unit.", ""]
