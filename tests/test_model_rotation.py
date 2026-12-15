import numpy as np
import pytest

from voynich_glyphs.registration.model_rotation import RotatedView


def test_rotated_crop_backprojects_ink_and_rejects_padding():
    rgb = np.zeros((40, 50, 3), dtype=np.uint8)
    rgb[15:20, 20:30, 0] = 255
    view = RotatedView.from_degrees((10, 5, 45, 37), 118)
    rotated = view.render(rgb)
    ys, xs = np.where((rotated[:, :, 0] > 128) & (rotated[:, :, 1] == 0))
    left, top, right, bottom = view.s1_box((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    assert 15 < left <= 21 and 29 <= right < 35
    assert 8 < top <= 16 and 19 <= bottom < 27
    assert view.s1_box((0, 0, 2, 2)) is None


@pytest.mark.parametrize("turns", range(4))
def test_quarter_turn_maps_full_crop_without_padding_or_edge_loss(turns):
    rgb = np.arange(60, dtype=np.uint8).reshape((4, 5, 3))
    view = RotatedView.from_degrees((1, 0, 5, 3), turns * 90)
    np.testing.assert_array_equal(view.render(rgb), np.rot90(rgb[:3, 1:], -turns))
    assert view.s1_box((0, 0, *view.size)) == (1, 0, 5, 3)
