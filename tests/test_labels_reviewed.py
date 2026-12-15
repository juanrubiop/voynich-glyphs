import json

from voynich_glyphs.config import Config
from voynich_glyphs.coverage.llm import Judge
from voynich_glyphs.labels.run import _unit_batches


def _free(unit_id, pos):
    return dict(unit_id=unit_id, folio="f1r", cand_id="piece", method="cc_projection",
                position=pos, x_min=pos, x_max=pos + 2, y_min=0, y_max=2,
                region_x0=pos, region_y0=0, region_w=2, region_h=2, rle=[0, 4])


def test_review_replays_original_slots_despite_new_ids_positions_and_added_units():
    old = [_free(f"old-{pos}", pos) for pos in range(7)]
    new = [_free("extra", -1)] + [dict(row, unit_id=f"new-{i}", position=i + 1)
                                  for i, row in enumerate(old)]
    plants = [dict(unit_id="plant-a"), dict(unit_id="plant-b")]
    opts = {"size": 4, "seed": 71}
    original, _ = _unit_batches(old, plants, None, opts)
    reviewed, added = _unit_batches(new, plants, old, opts)
    original_ids = [[r["unit_id"].replace("old-", "new-") for r in batch] for batch in original]
    assert [[r["unit_id"] for r in batch] for batch in reviewed] == [*original_ids, ["extra"]]
    assert added == {"extra"}


def test_review_treats_a_changed_mask_as_new_even_if_unit_id_stays_the_same():
    old = [_free("changed", 0), _free("dropped", 2), _free("shared", 4)]
    new = [dict(old[0], rle=[0, 1, 1, 2]), old[2]]
    batches, added = _unit_batches(new, [], old, {"size": 2, "seed": 9})
    assert [[r["unit_id"] for r in batch] for batch in batches] == [["shared"], ["changed"]]
    assert added == {"changed"}


def test_review_reads_shared_repeats_and_writes_new_repeats_only_to_side_cache(tmp_path, monkeypatch):
    lc = Config.load("configs/labels_reviewed.yaml").data
    assert lc["model"]["max_workers"] == 2 and lc["model"]["backend"] == "codex_exec"
    lc = dict(lc, paths={"read_cache": "shared", "cache": "side"})
    # Invoke the real cache logic while replacing its only external subprocess.
    judge = Judge(lc, tmp_path, dry_run=True)
    judge.dry_run = False
    made = []

    def fake_call(prompt, image, schema):
        made.append(image)
        return {"Q1": "A1"}, {}, "test-thread"

    monkeypatch.setattr(judge, "_codex_call", fake_call)
    data = {"parsed": {"Q1": "B1"}, "usage": {}, "model": judge.label}
    prior = judge.key("prompt", b"old image", {}, 0)
    archive = tmp_path / "shared" / prior[:2] / f"{prior}.json"
    archive.parent.mkdir(parents=True)
    archive.write_text(json.dumps(data))
    cached = judge.ask("prompt", b"old image", {}, 0, 0)
    assert cached["cached"] and cached["parsed"] == data["parsed"]
    fresh = judge.ask("prompt", b"changed image", {}, 0, 0)
    assert not fresh["cached"] and fresh["parsed"] == {"Q1": "A1"}
    assert judge.ask("prompt", b"changed image", {}, 0, 0)["cached"]
    assert made == [b"changed image"]
    assert list((tmp_path / "shared").rglob("*.*")) == [archive]
    assert {p.stem for p in (tmp_path / "side").rglob("*.json")} == {fresh["key"]}
