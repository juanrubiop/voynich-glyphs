"""Refinement must reuse the source masks and move whole L4 edges along the saved reading axis."""

import cv2
import numpy as np

from voynich_glyphs import rle
from voynich_glyphs.glyphs.ring_quality import counter_rims, refine_alignment
from voynich_glyphs.glyphs.segment import build, seg_mask


OPTIONS = dict(rim_labels=["A1"], min_counter_px=6, max_counter_aspect=3, pen_depth_quantile=.8,
               rim_pen_widths=1.35, max_shift_widths=1, boundary_shift_weight=1.5, rim_weight=8,
               min_rim_iou_gain=.12, min_rim_iou=.5)
GLYPHS = dict(width_sigma=.5, cut_weight=2, link_weight=2,
              align=dict(max_span_factor=3, max_span_slack_px=20, alternative_delta=1))


def word():
    image = np.zeros((32, 54), np.uint8)
    cv2.circle(image, (14, 14), 8, 1, 3)
    cv2.line(image, (33, 18), (44, 13), 1, 3)
    ys, xs = np.nonzero(image)
    # Seed paths cover each half of the ring and the separate glyph. A reverse
    # reading makes the stroke the first glyph and the circle the second.
    edges = [dict(edge_id=name, path_x=xs[keep] + .5, path_y=ys[keep] + .5) for name, keep in
             (("left", xs < 14), ("right", (xs >= 14) & (xs < 28)), ("stroke", xs >= 28))]
    graph = build("w", 0, 0, image.astype(bool), edges, axis=(-1., 0.))
    units = []
    for label, i, j in [("B1", 0, 2), ("A1", 2, 3)]:
        units.append(dict(label=label, edge_ids=graph.edge_ids[i:j], region_x0=0, region_y0=0,
                          region_h=image.shape[0], region_w=image.shape[1], rle=rle.encode(seg_mask(graph, i, j))))
    return graph, units


def test_reassemble_rim_from_complete_edge_ranks_without_changing_union():
    graph, units = word()
    rims = counter_rims(graph, OPTIONS)
    result = refine_alignment(graph, units, {"A1": 1, "B1": 1}, GLYPHS, OPTIONS, rims)
    assert result.cuts == [0, 1, 3]
    assert np.isclose(result.total, sum(result.costs))
    stroke, loop = (seg_mask(graph, i, j) for i, j in zip(result.cuts, result.cuts[1:]))
    assert not (stroke & loop).any()
    assert np.array_equal(stroke | loop, graph.mask)
    assert not np.any(loop[:, 28:])
    assert graph.edge_ids[1:] == ["right", "left"]


def test_skip_changed_source_mask_and_nonmatching_edges():
    graph, units = word()
    rims = counter_rims(graph, OPTIONS)
    bad = [dict(units[0], rle=units[1]["rle"]), units[1]]
    assert refine_alignment(graph, bad, {}, GLYPHS, OPTIONS, rims) is None
    bad = [dict(units[0], edge_ids=["augmented"]), units[1]]
    assert refine_alignment(graph, bad, {}, GLYPHS, OPTIONS, rims) is None


def test_open_letter_has_no_counter_candidate():
    graph, _ = word()
    graph.mask[:, 13:15] = False
    assert counter_rims(graph, OPTIONS) is None


def test_paired_sheet_keeps_same_native_crop_when_a_loop_moves():
    from scripts.inspect_ring_cuts import pair_panel
    graph, before = word()
    mask = seg_mask(graph, 1, 3)
    def row(mask):
        ys, xs = np.nonzero(mask)
        return dict(x_min=xs.min(), x_max=xs.max()+1, y_min=ys.min(), y_max=ys.max()+1,
                    region_x0=0, region_y0=0, region_h=mask.shape[0], region_w=mask.shape[1], rle=rle.encode(mask))
    old = row(rle.decode(before[1]["rle"], graph.mask.shape))
    new = row(mask)
    panel = np.asarray(pair_panel(np.full((*mask.shape, 3), 255, np.uint8), old, new, 64, 4))
    left = panel[:, :64, 1] < 240
    right = panel[:, 64:, 1] < 240
    assert left.any() and (right & ~left).any() and not (left & ~right).any()


def test_complete_rim_can_lose_excess_ink_but_cannot_be_broken_or_replaced():
    from voynich_glyphs.glyphs.ring_quality import preserves_complete_rim
    graph, _ = word()
    assert preserves_complete_rim(graph, (0, 3), (1, 3))
    assert not preserves_complete_rim(graph, (1, 3), (2, 3))
    assert not preserves_complete_rim(graph, (1, 3), (0, 2))


def test_fleck_measure_counts_secondary_components_and_their_transfer():
    from scripts.inspect_ring_cuts import fleck_counts
    shape = (12, 12)
    masks = []
    for pos in range(2):
        ink = np.zeros(shape, bool)
        ink[2:6, 1 + 6*pos:5 + 6*pos] = True
        masks.append(ink)
    def unit(pos, fleck):
        mask = masks[pos].copy()
        mask[9, 6] = fleck
        return dict(word_id="w", label=["A1", "K1"][pos], position=pos, reader_word_index=0,
                    region_x0=2, region_y0=1, region_h=12, region_w=12, rle=rle.encode(mask))
    pairs = [(unit(0, True), unit(0, False)), (unit(1, False), unit(1, True))]
    counts = fleck_counts(pairs, 2)["counts"]
    assert counts["changed_a1"]["before"]["with_flecks"] == 1
    assert counts["changed_a1"]["after"]["secondary_pixels"] == 0
    assert counts["changed_other_rf"]["before"]["with_flecks"] == 0
    assert counts["changed_other_rf"]["after"]["secondary_pixels"] == 1
    assert fleck_counts(pairs, 1)["counts"]["all_a1"]["before"]["with_flecks"] == 0
