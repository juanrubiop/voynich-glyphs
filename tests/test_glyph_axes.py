"""Reading geometry of short concentric lines and labels in the S1 image frame."""

import numpy as np
import pytest

from voynich_glyphs.glyphs.axis import arc_loci, candidates, horizontal_label_fields


ARC = {"types": ["Pb"], "min_chords": 4, "min_direction_ratio": 0.3,
       "min_tangent_cosine": 0.85, "min_support_fraction": 0.8}
LABELS = {"types": ["Ls"], "min_words": 6, "min_box_aspect": 1.5, "min_wide_fraction": 0.75}


def _boxes(line, points, folio="f", typ="Pb"):
    return [{"folio": folio, "locus_type": typ, "line_id": line, "box_index": i,
             "box_x": x - 10, "box_y": y - 5, "box_w": 20, "box_h": 10}
            for i, (x, y) in enumerate(points)]


@pytest.mark.parametrize("sign", [1, -1])
def test_ordered_short_arcs_share_a_centre(sign):
    centre = np.array([400, 300])
    words = []
    for i, phi in enumerate(np.linspace(-np.pi, np.pi, 6, endpoint=False)):
        angles = phi + sign * np.array([-0.2, 0.2])
        points = centre + (70 + 10 * i) * np.c_[np.cos(angles), np.sin(angles)]
        words.extend(_boxes(str(i), points))
    words.extend(_boxes("left", [centre + [-90, 0]]))
    words.extend(_boxes("distant", [centre + [0, 900]]))
    fits = arc_loci(words[::-1], ARC)  # box order, independent of input row order
    assert np.allclose(fits["f", "left"], [*centre, 90, sign])
    assert ("f", "distant") not in fits
    xx = np.array([310, 310], float)
    yy = np.array([301, 299], float)
    mask = np.ones((3, 1), bool)
    word = next(w for w in words if w["line_id"] == "left")
    (rd,) = candidates(word, mask, 310, 299, {}, {}, {}, arc=fits["f", "left"])
    along = rd.proj(xx - 310, yy - 299)
    assert np.isclose(np.diff(along).item(), 2 * sign, atol=0.01)  # continuous across atan2 seam


def test_parallel_lines_provide_no_arc_centre():
    words = [w for i in range(10) for w in _boxes(str(i), [(0, 20 * i), (100, 20 * i)])]
    assert arc_loci(words, ARC) == {}


def test_mixed_circulation_rejects_arc_model():
    words = []
    for i, phi in enumerate(np.linspace(-np.pi, np.pi, 6, endpoint=False)):
        angles = phi + (-1) ** i * np.array([-0.2, 0.2])
        words += _boxes(str(i), 100 * np.c_[np.cos(angles), np.sin(angles)])
    assert arc_loci(words, ARC) == {}


def test_bottom_zodiac_label_has_fixed_leftward_reading():
    word = {"locus_type": "Lz", "folio": "f", "line_id": "f.7"}
    p = {"min_elongation": 1.3, "tangent_label_types": ["Lz"]}
    mask = np.ones((1, 21), bool)
    (rd,) = candidates(word, mask, 0, 100, {}, {"f": (10, 0)}, p)
    assert rd.mode == "label_tangent_cw"
    assert np.allclose(rd.tangent, (-1, 0))
    assert rd.proj(np.array([0, 20]), np.array([0, 0])).tolist() == [0, -20]
    assert len(candidates(word, mask, 0, 100, {}, {}, p)) == 2


def test_horizontal_label_evidence_is_local_to_page_and_type():
    words = _boxes("a", [(i * 20, 0) for i in range(8)], typ="Ls")
    words += _boxes("b", [(i * 20, i * 20) for i in range(8)], folio="g", typ="Ls")
    for w in words:
        if w["folio"] == "g":
            w["box_w"] = w["box_h"]
    words += _boxes("c", [(0, 10)], folio="h", typ="Ls")
    words += _boxes("d", [(i * 20, 0) for i in range(8)], typ="Lz")
    assert horizontal_label_fields(words, LABELS) == {("f", "Ls")}
    (rd,) = candidates(words[0], np.ones((30, 2), bool), 0, 0, {}, {}, {}, horizontal_labels=True)
    assert rd.mode == "label_x" and rd.tangent == (1, 0)


def test_inward_labels_use_their_own_ring_and_fall_back_without_a_fit():
    from voynich_glyphs.glyphs.axis import inward_label_centres
    groups = {"f": [{"ring_locus": 2, "label_loci": [5, 6]},
                    {"ring_locus": 8, "label_loci": [10, 11]}]}
    local = inward_label_centres({("f", "f.2"): (100, 40, 30)}, groups)
    assert local == {("f", "f.5"): (100, 40), ("f", "f.6"): (100, 40)}
    field = {"f": (3, 40)}  # foldout median is on the other side of the label
    mask = np.ones((1, 21), bool)
    p = {"min_elongation": 1.3}
    for line, count in [("f.5", 1), ("f.11", 2)]:
        word = dict(folio="f", line_id=line, locus_type="L0")
        reads = candidates(word, mask, 35, 40, {}, field, p, inward_centre=local.get(("f", line)))
        assert len(reads) == count
        if count == 1:
            assert reads[0].mode == "radial_in" and reads[0].tangent == (1, 0)
            assert np.diff(reads[0].proj(np.arange(4), np.zeros(4))).tolist() == [1, 1, 1]


def test_measured_upright_block_reading_projects_in_original_s1_frame():
    from voynich_glyphs.glyphs.axis import upright_axes
    axes = upright_axes({"f": [{"loci": [139, 141], "rotate_clockwise_deg": 90}]})
    assert sorted(axes) == [("f", "f.139"), ("f", "f.140"), ("f", "f.141")]
    word = dict(folio="f", line_id="f.140", locus_type="Pb")
    (rd,) = candidates(word, np.ones((3, 10), bool), 20, 10, {}, {}, {}, upright_axis=axes["f", "f.140"])
    assert rd.mode == "rotated_block" and np.allclose(rd.tangent, (0, -1))
    np.testing.assert_allclose(rd.proj(np.array([2, 2]), np.array([3, 2])), [-3, -2])
