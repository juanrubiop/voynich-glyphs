import numpy as np

from scripts.inspect_fill_glyphs import overlay
from voynich_glyphs import rle


def test_native_rle_clipped_to_l2_box_and_empty_units():
    source = np.full((2, 3, 3), 180, dtype=np.uint8)
    mask = np.array([[True, False, False, False], [False, True, False, True], [False, False, True, False]])
    inside = dict(region_x0=9, region_y0=19, region_w=4, region_h=3, position=0, rle=rle.encode(mask))
    outside = dict(inside, region_x0=5)
    result, visible = overlay(source, (10, 20, 13, 22), [inside, outside])
    assert visible == 1
    assert (result != source).any(axis=2).tolist() == [[True, False, True], [False, True, False]]
    native, count = overlay(source, (10, 20, 13, 22), [])
    assert count == 0
    assert np.array_equal(native, source)
