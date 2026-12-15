from types import SimpleNamespace

import numpy as np

from voynich_glyphs.registration.model_paragraphs import paragraph_tiles


def test_density_peaks_restrict_transcript_without_supplying_word_positions():
    image = np.full((150, 100, 3), 255, np.uint8)
    for y in [30, 70, 105]:
        image[y:y + 3, 10:90:2] = 0
    words = [SimpleNamespace(locus_type="P0", locus_id=f"folio.{n}") for n in range(3)]
    p = dict(focus={}, default_focus=(0, 0, 1, 1), min_separation_px=15, smoothing_sigma_px=2,
             min_peak_prominence=0.01, line_group=1, context_px=25, max_width_px=100, overlap_x=12)
    cfg = {"model_boxes": {"paragraphs": p}, "registration": {"ink_proxy": {"channel": 1, "blackhat_kernel_px": 9}}}
    region = (0, 0, 100, 150)
    batches = paragraph_tiles(image, "folio", words, region, cfg)
    assert [batch for _, batch, _ in batches] == [[word] for word in words]
    assert all(0 <= y0 < y1 <= 150 and (x0, x1) == (0, 100) for (x0, y0, x1, y1), _, _ in batches)
    assert all(first[0][3] > second[0][1] for first, second in zip(batches, batches[1:]))
    assert paragraph_tiles(image, "folio", words[:-1], region, cfg) is None
    words[0].locus_type = "Cc"
    assert paragraph_tiles(image, "folio", words, region, cfg) is None
