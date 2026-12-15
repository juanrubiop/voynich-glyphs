import numpy as np

from voynich_glyphs.wordink import RingBand, ring_bands


def test_ring_band_filters_disconnected_ink_but_keeps_tall_glyph():
    # At (10, 0) the band normal points right. The long leg touches the core, while the
    # detached mark lies on a neighbouring ring. Moving the crop origin must preserve both.
    mask = np.zeros((7, 17), bool)
    mask[1, 2:16] = True
    mask[5, 14:17] = True
    band = RingBand(cx=100, cy=200, radius=10, half=2, core=1)
    kept = band.keep_components(mask, x0=108, y0=199)
    np.testing.assert_array_equal(kept[1], mask[1])
    assert not kept[5].any()
    assert not band.keep_components(np.zeros_like(mask), 108, 199).any()


def test_ring_body_is_per_locus_and_off_ring_word_is_guarded():
    p = dict(min_ink_px=3, min_words=3, guard_factor=1, band_factor=2, core_factor=0.5)
    positions = [(50, 0), (0, 50), (-70, 0), (0, -50), (36, -36)]
    masks = {str(i): (np.ones((7, 7), bool), x - 3, y - 3) for i, (x, y) in enumerate(positions)}
    words = [dict(folio="f", line_id="f.1", locus_type="Cc", word_id=wid) for wid in masks]
    circles = {("f", "f.1"): (0, 0, 50)}
    bands = ring_bands(words, masks, circles, p)
    assert "0" in bands and "4" in bands
    assert "2" not in bands
    # Without samples surrounding the centre, an algebraic fit to a short or degenerate arc
    # is too weak to decide which ink to remove.
    assert not ring_bands([words[0], words[1], words[4]], masks, circles, p)
