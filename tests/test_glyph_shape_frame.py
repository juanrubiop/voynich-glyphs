import numpy as np
import pytest

from voynich_glyphs.glyphs.segment import shape_raster


@pytest.mark.parametrize("turns, axis", [(1, (0., -1.)), (2, (-1., 0.)), (3, (0., 1.))])
def test_reading_frame_prototype_is_rotation_invariant(turns, axis):
    # Asymmetric ascender distinguishes a rotation from a reflection or a reversed reading.
    ink = np.zeros((20, 32), bool)
    ink[2:16, 5:9] = True
    ink[13:16, 5:24] = True
    upright = shape_raster(ink)
    rotated = np.rot90(ink, turns)
    assert np.array_equal(upright, shape_raster(rotated, axis))
    assert not np.array_equal(upright, shape_raster(rotated))
