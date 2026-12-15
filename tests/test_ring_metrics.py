import numpy as np

from scripts.compare_ring_glyphs import enclosed_ink_loop
from voynich_glyphs import rle


def test_a1_loop_proxy_at_crop_boundary():
    mask = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=bool)

    def has_loop():
        return enclosed_ink_loop({"rle": rle.encode(mask), "region_h": 3, "region_w": 3})

    assert has_loop()  # a loop of diagonally touching ink pixels
    mask[0, 1] = False
    assert not has_loop()
    mask[:] = False
    assert not has_loop()
