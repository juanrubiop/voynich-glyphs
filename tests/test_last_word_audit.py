import numpy as np
from PIL import Image

from scripts.last_word_audit import claimed_context, select_sample
from voynich_glyphs import rle


def test_sample_stratifies_reasons_without_reusing_merged_reader_identity():
    def row(rd, i, wid, reason):
        return dict(reader=rd, locus_id="f10.1", word_index=i, folio="f10", box_ids=wid, reason=reason)

    gaps = [row("RF", 1, "a b", "merged"), row("ZL", 2, "c", "no graph"),
            row("ZL", 3, "", "no link")]
    params = dict(seed=5, top_folios=1, per_folio_reason=2, other_per_reason=1)
    result = select_sample(gaps, params)
    assert len(result) == 2
    assert {r["reason"] for _, rows in result for r in rows} == {"merged", "no graph"}
    assert select_sample(list(reversed(gaps)), params) == result


def test_ownership_context_uses_other_words_of_displayed_reader_in_native_coordinates():
    box = dict(box_x=4, box_y=3, box_w=4, box_h=3)
    unit = dict(method="RF", word_id="neighbour", x_min=3, x_max=5, y_min=4, y_max=4,
                region_x0=3, region_y0=4, region_w=3, region_h=1, rle=rle.encode(np.ones((1, 3))))
    inside = dict(unit, x_min=5, x_max=7, region_x0=5)
    _, pixels = claimed_context(Image.new("RGB", (20, 10)), box, [
        unit, dict(inside, method="ZL"), dict(inside, word_id="target"),
        dict(inside, word_id="merged_partner"), unit
    ], "RF", {"target", "merged_partner"}, {"ownership_context_heights": 2})
    assert pixels == 2
