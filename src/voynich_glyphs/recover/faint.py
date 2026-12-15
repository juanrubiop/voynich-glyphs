"""Carry complete L5 faint alignments into a fresh recovery after applying its L9 ink decisions."""

from collections import Counter, defaultdict

import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.glyphs.faint_anchor import _ownership
from voynich_glyphs.glyphs.faint_native import reader_gaps
from voynich_glyphs.recover.attach import Part, union_region
from voynich_glyphs.recover.pixels import overlap_views, remove_from_word


def _pair(row):
    return row["word_id"], row["method"]


def _mask(unit):
    return rle.decode(unit["rle"], (unit["region_h"], unit["region_w"]))


def _read_current(path, chash, **kwargs):
    table = pq.read_table(path, **kwargs)
    if set(table["config_hash"].unique().to_pylist()) - {chash}:
        raise ValueError(f"{path}: different pipeline config hash")
    return table.to_pylist()


def _anchor_conflicts(anchors, proposed_units, recovered_units, readers, pieces, parts_by_word):
    """Check ownership in the current L10 frame for the line-initial cuts selected at L5."""
    if not anchors:
        return set()
    pages = {u["folio"] for u in proposed_units if _pair(u) in anchors}
    by_page, page_pieces = defaultdict(list), defaultdict(list)
    for u in recovered_units:
        if u["folio"] in pages and u["method"] in readers and u["x_min"] is not None:
            by_page[u["folio"]].append(u)
    for piece in pieces:
        if piece.folio in pages:
            page_pieces[piece.folio].append(piece)

    blocked = set()
    for u in proposed_units:
        pair = _pair(u)
        if pair not in anchors or pair in blocked:
            continue
        x, y = u["region_x0"], u["region_y0"]
        bounds = (x, y, x + u["region_w"], y + u["region_h"])
        mask = _mask(u)
        foreign, _ = _ownership(by_page[u["folio"]], u["word_id"], bounds)
        if (mask & foreign).any():
            blocked.add(pair)
            continue
        for piece in page_pieces[u["folio"]]:
            views = overlap_views(x, y, mask, piece.x0, piece.y0, piece.mask)
            if views is None or not (views[0] & views[1]).any():
                continue
            # A split piece may contain both this word's part and another recipient's ink.
            own = [p for p in parts_by_word.get(u["word_id"], ()) if p.cand_id == piece.cand_id]
            unowned = piece.mask.copy()
            remove_from_word(unowned, piece.x0, piece.y0, own)
            cut, other = overlap_views(x, y, mask, piece.x0, piece.y0, unowned)
            if (cut & other).any():
                blocked.add(pair)
                break
    return blocked


def compose_faint(cfg, units, words, removed, pieces, parts_by_word):
    """Update zero-unit L10 rows only. A partial split or merge blocks the entire reader task."""
    directory = cfg.path_of("glyphs") / "faint"
    chash = cfg.hash
    proposals = _read_current(directory / "words.parquet", chash)
    proposed_units = _read_current(directory / "units.parquet", chash)
    counts = Counter(map(_pair, proposed_units))
    if counts != Counter({_pair(w): w["n_units"] for w in proposals}):
        raise ValueError(f"{directory}: proposed word counts differ from the unit table")
    if not proposals:
        return set(), set(), 0

    gaps, loci = reader_gaps(cfg, words)
    # A linked token can span several boxes, including boxes on different physical frames.
    identities = {}
    linked = defaultdict(set)
    blocked = set()
    for proposal in proposals:
        pair = _pair(proposal)
        locus, indices = loci[pair]
        keys = {(pair[1], locus, i) for i in indices}
        identities[pair] = keys
        if not keys <= gaps[proposal["folio"]]:
            blocked.add(pair)
        for key in keys:
            linked[key].add(pair)

    # Proposals use original S1 geometry, so a word's own placement need not intersect
    # a reviewed piece for one of its expanded glyph masks to include that piece.
    for u in proposed_units:
        exclusions = removed.get(u["folio"])
        if exclusions and remove_from_word(_mask(u), u["region_x0"], u["region_y0"], exclusions):
            blocked.add(_pair(u))
    anchors = {_pair(w) for w in proposals if w["status"] == "aligned_faint_line_initial_anchor"} - blocked
    blocked.update(_anchor_conflicts(anchors, proposed_units, units, cfg["glyphs"]["readers"], pieces, parts_by_word))
    pending = list(blocked)
    while pending:
        for key in identities[pending.pop()]:
            for neighbor in linked[key] - blocked:
                blocked.add(neighbor)
                pending.append(neighbor)

    added = [u for u in proposed_units if _pair(u) not in blocked]
    kept = identities.keys() - blocked
    words[:] = [w for w in words if _pair(w) not in kept]
    words.extend(w for w in proposals if _pair(w) in kept)
    units.extend(added)
    return {u["unit_id"] for u in added}, blocked, len({key for pair in kept for key in identities[pair]})


def retain_previous_faint(cfg, comparison_dir, blocked, page_pieces, ordinary):
    """Preserve any non-L9 ink from a previously accepted task that review now blocks."""
    if not blocked:
        return
    ids = sorted({wid for wid, _ in blocked})
    filters = [("word_id", "in", ids)]
    directory = cfg.path_of("processed") / comparison_dir
    chash = cfg.hash
    previous = _read_current(directory / "words.parquet", chash, filters=filters,
                             columns=["config_hash", "word_id", "method", "status"])
    old_pairs = {_pair(w) for w in previous if _pair(w) in blocked and w["status"].startswith("aligned_faint_")}
    if not old_pairs:
        return
    cols = ["config_hash", "word_id", "method", "folio", "rle", "region_x0", "region_y0", "region_w", "region_h"]
    masks = defaultdict(list)
    for u in _read_current(directory / "units.parquet", chash, filters=filters, columns=cols):
        if _pair(u) in old_pairs:
            ink = _mask(u)
            x, y = u["region_x0"], u["region_y0"]
            remove_from_word(ink, x, y, page_pieces.get(u["folio"], ()))
            if ink.any():
                masks[u["folio"], u["word_id"]].append(Part(u["word_id"], "", x, y, ink))
    # retain_word_ink emits one status per original word. Coalesce masks from its
    # different readers, including the ordinary mask already recorded by the L10 refit.
    for folio in {folio for folio, _ in masks}:
        for part in ordinary[folio]:
            masks[folio, part.word_id].append(part)
        ordinary[folio] = []
    for (folio, wid), (first, *others) in masks.items():
        x, y, ink = first.x0, first.y0, first.mask
        if others:
            x, y, ink, _ = union_region(x, y, ink, others)
        ordinary[folio].append(Part(wid, "", x, y, ink))
