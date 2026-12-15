import numpy as np
import pytest

from voynich_glyphs.registration.model_ring import RingView


def test_strip_wrap_maps_the_same_word_to_the_same_s1_box_and_rejects_gutters():
    ring = RingView.from_config(dict(center_px=[55, 55], inner_radius_px=20, outer_radius_px=40,
                                     start_clock_deg=0), dict(parts=4, overlap_px=8, gap_px=4),
                                (0, 0, 110, 110))
    w = ring.body_width
    box = ring.s1_box((6, 3, 10, 10))  # straddles the north cardinal point
    assert box == pytest.approx(ring.s1_box((6 + w, 75, 10 + w, 82)))
    assert box[1] == pytest.approx(55 - 37)
    assert ring.s1_box((0, 19, 10, 25)) is None
    assert ring.s1_box((0, 21, 10, 22)) is None
    rgb = np.zeros((110, 110, 3), np.uint8)
    rgb[15:35, 54:62] = 100
    strips = ring.render(rgb)
    assert strips.shape == (92, w + 16, 3)
    assert strips[8, 8, 0] == 100
    assert np.all(strips[20:24] == 255)
    with pytest.raises(ValueError, match="region"):
        RingView.from_config(dict(center_px=[5, 5], inner_radius_px=20, outer_radius_px=40,
                                  start_clock_deg=0), dict(parts=4, overlap_px=8, gap_px=4), (0, 0, 110, 110))


def test_single_spiral_strip_keeps_inner_and_outer_tracks_in_separate_s1_radii():
    ring = RingView.from_config(dict(center_px=[55, 55], inner_radius_px=10, outer_radius_px=40,
                                     start_clock_deg=90), dict(parts=1, overlap_px=8, gap_px=4),
                                (0, 0, 110, 110))
    # At the opening seam the strip reads downward. Later turns are nearer the centre.
    outer = ring.s1_box((8, 1, 13, 6))
    inner = ring.s1_box((8, 21, 13, 26))
    assert outer[0] > inner[2] and outer[1] == inner[1] == 55
    # A full revolution touches all four cardinal extrema.
    np.testing.assert_allclose(ring.s1_box((8, 0, 8 + ring.body_width, 30)), [15, 15, 95, 95])
