import numpy as np

from voynich_glyphs import rle
from voynich_glyphs.glyphs.faint_filter import apply_cut_review, cut_fingerprint


def unit(wid, reader, index, position, x, pad=0):
    mask = np.pad(np.array([[True, False], [True, True]]), pad)
    return dict(word_id=wid, method=reader, reader_word_index=index, position=position, region_x0=x - pad,
                region_y0=30 - pad, region_h=mask.shape[0], region_w=mask.shape[1], rle=rle.encode(mask))


def decision(reader, index):
    return dict(reader=reader, locus_id="f.1", word_index=index, status="rescued", reason="accepted",
                threshold=0.3, variant="registered_box", pruned=True)


def test_cut_hash_uses_only_box_order_and_tight_s1_ownership():
    first = unit("a", "GC", 0, 0, 100)
    second = unit("a", "GC", 0, 1, 120)
    fingerprint = cut_fingerprint([second, first])
    same = [dict(unit("a", "RF", 7, pos, x, pad=3), config_hash="other", label="other label")
            for pos, x in [(0, 100), (1, 120)]]
    assert cut_fingerprint(same) == fingerprint
    assert cut_fingerprint([dict(first, word_id="b"), second]) != fingerprint
    assert cut_fingerprint([dict(first, region_x0=101), second]) != fingerprint
    assert cut_fingerprint([dict(first, position=1), dict(second, position=0)]) != fingerprint
    different_pixels = dict(first, rle=rle.encode(np.array([[True, True], [False, True]])))
    assert cut_fingerprint([different_pixels, second]) != fingerprint


def test_rejection_removes_complete_splits_merges_and_identical_reader_cuts_only():
    units = [unit("a", rd, i, i, 100 + i * 10) for rd in ("RF", "GC", "ZL") for i in [0, 1]]
    units[-1]["region_x0"] += 1  # ZL has a visibly different second cut.
    units += [unit(wid, "RF", 2, pos, x) for wid, pos, x in [("b", 0, 200), ("c", 1, 220)]]
    units += [unit("e", "RF", 3, 0, 300)]
    links = {("a", rd): ("f.1", (0, 1)) for rd in ("RF", "GC", "ZL")}
    links.update({(wid, "RF"): ("f.1", (2,)) for wid in ["b", "c", "d"]})  # d has no assigned cut.
    links["e", "RF"] = ("f.1", (3,))
    words = [dict(word_id=wid, method=rd) for wid, rd in links]
    audit = [decision(rd, i) for rd in ("RF", "GC", "ZL") for i in [0, 1]]
    audit.extend([decision("RF", 2), decision("RF", 3)])
    reasons = {cut_fingerprint(units[:2]): "one loop split in two", cut_fingerprint(units[7:8]): "wrong word"}
    cfg = {"faint": {"review_rejections": [dict(fingerprint=fp, reason=why) for fp, why in reasons.items()]}}
    kept, statuses, decisions, rejected = apply_cut_review(cfg, units, words, audit, links)
    assert kept == units[4:6] + units[-1:]
    assert rejected == units[:4] + units[6:8]
    assert {(w["word_id"], w["method"]) for w in statuses} == {("a", "ZL"), ("e", "RF")}
    for d in decisions:
        if d["reader"] == "ZL" or d["word_index"] == 3:
            assert d["status"] == "rescued"
        else:
            assert (d["status"], d["reason"], d["threshold"], d["variant"]) == (
                "missing", "visual_rejection", 0.3, "registered_box")
            assert d["review_reasons"] == [reasons[d["review_fingerprints"][0]]]
    assert all(r["status"] == "rescued" for r in audit)
    assert apply_cut_review({"faint": {}}, units, words, audit, links) == (units, words, audit, [])
