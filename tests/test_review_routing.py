from collections import defaultdict

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voynich_glyphs.config import REPO_ROOT, Config
from voynich_glyphs.recover.attach import Box, Part, part_hash
from voynich_glyphs.recover.review import apply_reviews, review_policy
from voynich_glyphs.wordink import Band, RingBand


def part(candidate, word, x, y=2):
    return Part(word, candidate, x, y, np.array([[True, False], [True, True]]))


def route(tmp_path, parts, votes, boxes=(), *, stale=(), extra_rows=(), review=None):
    cfg = Config({"paths": {"processed": str(tmp_path)}}, tmp_path / "cfg", tmp_path)
    rc = Config.load(REPO_ROOT / "configs/recover_reviewed.yaml").data
    table = tmp_path / "checks.parquet"
    rc["attachment_review"] = {**rc["attachment_review"], "table": table.name, **(review or {})}
    by_word, proposals, checks = defaultdict(list), {}, []
    for pt in parts:
        row = proposals.setdefault(pt.cand_id, {"folio": "f", "cand_id": pt.cand_id, "word_ids": []})
        row["word_ids"].append(pt.word_id)
        by_word[pt.word_id].append(pt)
        evidence = votes.get((pt.cand_id, pt.word_id))
        if evidence is not None:
            decision, repeat_votes = evidence
            checks.append({"config_hash": cfg.hash, "labels_config_hash": "labels", "folio": "f",
                           "cand_id": pt.cand_id, "word_id": pt.word_id, "decision": decision,
                           "part_hash": "old" if pt.cand_id in stale else part_hash(pt), "votes": repeat_votes})
    for overrides in extra_rows:
        checks.append({**checks[0], **overrides})
    pq.write_table(pa.Table.from_pylist(checks), table)
    result = apply_reviews(cfg, rc, by_word, list(proposals.values()), {"f": (boxes, 10)})
    return result, by_word, proposals


def test_each_exact_part_has_one_destination_and_weak_or_stale_votes_keep_the_proposal(tmp_path):
    parts = [part(name, "A", i) for i, name in enumerate(
        ["drawing", "folio", "other", "unsure", "mixed", "weak", "stale", "keep", "new"])]
    votes = {
        ("drawing", "A"): ("reject", ["drawing"] * 3),
        ("folio", "A"): ("reject", ["folio_number"] * 3),
        ("other", "A"): ("reject", ["other"] * 3),
        ("unsure", "A"): ("review", ["unsure"] * 3),
        ("mixed", "A"): ("reject", ["drawing", "other", "unsure"]),
        ("weak", "A"): ("reject", ["other"] * 2),
        ("stale", "A"): ("reject", ["drawing"] * 3),
        ("keep", "A"): ("keep", ["word_ink"] * 2),
    }
    res, by_word, proposals = route(tmp_path, parts, votes, stale={"stale"})
    assert [r.route for r in res.routes] == ["excluded_drawing", "folio_number", "free", "free"] + ["kept"] * 5
    assert [r.part for r in res.routes] == parts
    assert all(r.part_hash == part_hash(pt) for pt, r in zip(parts, res.routes))
    assert res.routes[0].votes == ["drawing"] * 3
    assert res.routes[0].check["labels_config_hash"] == "labels"
    assert res.routes[-1].check is None
    assert set(p.cand_id for p in by_word["A"]) == {"mixed", "weak", "stale", "keep", "new"}
    assert proposals["folio"]["rejected_px"] == 3
    assert proposals["unsure"]["rejected_word_ids"] == ["A"]
    assert proposals["stale"]["rejected_word_ids"] == []
    assert res.metadata["legacy_rejections"] == 6 and res.metadata["rejections_removed_by_threshold"] == 2
    assert res.metadata["stale_rejections"] == 1
    assert sum(count["pixels"] for count in res.metadata["routes"].values()) == 3 * len(parts)


def test_confirmed_split_recipient_precedes_unreviewed_box_and_receives_original_pixels(tmp_path):
    parts = [part("piece", "A", 10), part("piece", "B", 15)]
    boxes = [Box("A", 0, 0, 9, 8, line_id="l"), Box("B", 16, 0, 21, 8, line_id="l"),
             Box("C", 10, 0, 13, 8, line_id="l")]
    votes = {("piece", "A"): ("reject", ["other"] * 3), ("piece", "B"): ("keep", ["word_ink"] * 2)}
    res, by_word, _ = route(tmp_path, parts, votes, boxes)
    assert [(r.route, r.recipient) for r in res.routes] == [("reassigned", "B"), ("kept", "B")]
    assert set(by_word) == {"B"}
    assert [part_hash(p) for p in by_word["B"]] == [part_hash(p) for p in parts]


@pytest.mark.parametrize(("extra", "recipient"), [
    ([Box("b", 15, 0, 22, 8, line_id="l"), Box("wrong", 10, 0, 14, 8, line_id="r")], "b"),
    ([Box("b", 15, 0, 22, 8, line_id="l"), Box("near_tie", 16, 0, 24, 8, line_id="l")], None),
    ([Box("far", 26, 0, 34, 8, line_id="l")], None),
    ([Box("above", 11, 20, 15, 27, line_id="l")], None),
    ([Box("wrong", 10, 0, 14, 8, line_id="r")], None),
])
def test_unsure_goes_to_unambiguous_nearby_word_on_same_line_or_to_free(tmp_path, extra, recipient):
    boxes = [Box("a", 0, 0, 9, 8, line_id="l"), *extra]
    res, _, _ = route(tmp_path, [part("p", "a", 10)], {("p", "a"): ("review", ["unsure"] * 3)}, boxes)
    assert res.routes[0].recipient == recipient
    assert res.routes[0].route == ("reassigned" if recipient else "free")


def test_two_rejected_parts_cannot_be_exchanged(tmp_path):
    parts = [part("p", "a", 5), part("p", "b", 8)]
    boxes = [Box("a", 0, 0, 8, 8, line_id="l"), Box("b", 8, 0, 18, 8, line_id="l")]
    votes = {("p", "a"): ("reject", ["other"] * 3), ("p", "b"): ("reject", ["other"] * 3)}
    res, by_word, _ = route(tmp_path, parts, votes, boxes)
    assert not by_word and [r.route for r in res.routes] == ["free", "free"]


def test_historical_rejection_without_vote_evidence_keeps_writing(tmp_path):
    p = part("p", "a", 3)
    result, by_word, _ = route(tmp_path, [p], {("p", "a"): ("reject", None)})
    assert result.routes[0].reason == "insufficient_votes"
    assert result.routes[0].votes == [] and by_word["a"][0].mask is p.mask


@pytest.mark.parametrize(("extra", "message"), [({}, "duplicate"), ({"config_hash": "stale"}, "pipeline config")])
def test_review_table_must_identify_unique_decisions_in_same_build(tmp_path, extra, message):
    with pytest.raises(ValueError, match=message):
        route(tmp_path, [part("p", "a", 5)], {("p", "a"): ("reject", ["drawing"] * 3)},
              extra_rows=[extra])


def test_legacy_enabled_config_uses_side_build_policy_and_validates_rejection_thresholds():
    side = Config.load(REPO_ROOT / "configs/recover_reviewed.yaml")["attachment_review"]
    assert review_policy({"enabled": True, "table": side["table"]}) == side
    with pytest.raises(ValueError, match="more votes"):
        review_policy({**side, "min_votes": {**side["min_votes"], "drawing": side["min_votes"]["word_ink"]}})


def test_per_reason_threshold_uses_the_configured_count_even_on_legacy_reject(tmp_path):
    side = Config.load(REPO_ROOT / "configs/recover_reviewed.yaml")["attachment_review"]
    votes = {("p", "a"): ("reject", ["drawing"] * 3), ("q", "a"): ("reject", ["folio_number"] * 3)}
    changed = {"min_votes": {**side["min_votes"], "drawing": 4}}
    res, _, _ = route(tmp_path, [part("p", "a", 1), part("q", "a", 4)], votes, review=changed)
    assert [r.route for r in res.routes] == ["kept", "folio_number"]
    assert res.metadata["rejections_removed_by_threshold"] == 1


@pytest.mark.parametrize(("band", "competitor", "expected"), [
    # All three foreground samples lie inside the neighboring line's fitted core.
    (Band(3, 0, 4, 1), None, "neighbor"),
    (RingBand(10, 0, 3, 4, 1), None, "neighbor"),
    # A same-line geometric alternative without an adequate distance margin.
    (Band(3, 0, 4, 1), Box("ambiguous", 12, 0, 17, 7, line_id="source"), None),
    # L4 can retain the connected component through its half-width even when
    # only one of its three pixels falls inside the neighboring line's core.
    (Band(2, 0, 4, 0.4), None, None),
])
def test_rejected_part_can_follow_its_own_fitted_line_or_ring(tmp_path, band, competitor, expected):
    boxes = [Box("a", 9, 0, 18, 7, line_id="source"),
             Box("neighbor", 10, 0, 14, 7, band=band, line_id="another")]
    if competitor:
        boxes.append(competitor)
    res, _, _ = route(tmp_path, [part("p", "a", 10)], {("p", "a"): ("reject", ["other"] * 3)}, boxes)
    assert res.routes[0].recipient == expected
    assert res.routes[0].route == ("reassigned" if expected else "free")


def test_cross_line_core_share_default_preserves_explicit_legacy_limits():
    side = Config.load(REPO_ROOT / "configs/recover_reviewed.yaml")["attachment_review"]
    old_limits = {"max_distance_body": 0.3, "min_lead_body": 0.1}
    effective = review_policy({**side, "reassign": old_limits})["reassign"]
    assert effective == {**side["reassign"], **old_limits}
    with pytest.raises(ValueError, match="core_share"):
        review_policy({**side, "reassign": {**old_limits, "min_cross_line_core_share": 0}})


def test_restore_one_archived_mask_to_free_writing_and_keep_its_votes(tmp_path):
    a, b = part("piece", "a", 1), part("piece", "b", 7)
    votes = {("piece", w): ("reject", ["drawing"] * 3) for w in ("a", "b")}
    entry = {"folio": "f", "cand_id": a.cand_id, "word_id": a.word_id, "part_hash": part_hash(a)}
    result, assigned, _ = route(tmp_path, [a, b], votes, review={"restore_drawings": [entry]})
    restored, excluded = result.routes
    assert (restored.route, restored.reason, restored.recipient) == ("free", "restored_writing", None)
    assert restored.part_hash == entry["part_hash"] and restored.votes == ["drawing"] * 3
    assert (excluded.route, excluded.reason) == ("excluded_drawing", "drawing")
    assert result.metadata["restore_drawings"] == [entry] and not assigned


@pytest.mark.parametrize(("overrides", "stale", "evidence", "error"), [
    ({"part_hash": "different"}, (), "drawing", "mask changed"),
    ({"word_id": "wrong"}, (), "drawing", "no current proposal"),
    ({}, ("piece",), "drawing", "reason stale"),
    ({}, (), "other", "reason other"),
])
def test_restore_requires_same_mask_and_current_drawing_votes(tmp_path, overrides, stale, evidence, error):
    p = part("piece", "a", 1)
    entry = {"folio": "f", "cand_id": p.cand_id, "word_id": p.word_id, "part_hash": part_hash(p), **overrides}
    with pytest.raises(ValueError, match=error):
        route(tmp_path, [p], {("piece", "a"): ("reject", [evidence] * 3)}, stale=stale,
              review={"restore_drawings": [entry]})
