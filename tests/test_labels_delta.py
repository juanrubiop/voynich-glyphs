import json

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from PIL import Image

from voynich_glyphs.config import Config
from voynich_glyphs.labels import delta
from voynich_glyphs.labels.run import suggestion
from voynich_glyphs.sources.http import sha256_file


def test_changed_only_review_keeps_old_panel_slots_and_votes_for_unchanged_masks(tmp_path, monkeypatch):
    labels = Config.load("configs/labels.yaml").data
    labels.update(l10_dir="l10_reviewed")
    labels["model"]["max_workers"] = 2
    labels["paths"] = {"cache": "old/cache"}
    root = Config.load("configs/pilot.yaml").root
    pages = [{"folio": "f1r", "s1_image_id": "test"}]
    options = dict(pilot=pages, build={"labels": {"backend": "codex_exec", "max_workers": 2}})
    def pipeline(directory):
        return Config(dict(options, paths={"processed": directory, "interim": directory + "/interim",
                                           "schemas": str(root / "schemas")}), tmp_path, tmp_path)
    old, new = pipeline("old"), pipeline("new")
    prior = old.path_of("processed") / "l11_reviewed"
    (prior / "qa").mkdir(parents=True)
    label_dir = old.path_of("interim") / "live"
    label_dir.mkdir(parents=True)
    spec = label_dir / "labels_reviewed.yaml"
    spec.write_text(yaml.safe_dump(labels))
    old_base = dict(layer_version="test", config_hash=old.hash, labels_config_hash=Config.load(spec).hash,
                    recover_config_hash="old-recovery", model="codex_exec:gpt-6.2-sol")
    def unit(pos, cfg, uid, mask):
        return dict(folio="f1r", cand_id="c", unit_id=uid, method="cc_projection", position=pos,
                    x_min=pos, x_max=pos+2, y_min=0, y_max=2, region_x0=pos, region_y0=0,
                    region_w=2, region_h=2, rle=mask, config_hash=cfg.hash, recover_config_hash="old-recovery")
    # Change pixels while retaining one ID. Change the other ID while retaining all pixels.
    old_units = [unit(0, old, "A", [0, 4]), unit(2, old, "B", [0, 4])]
    new_units = [unit(0, new, "A", [0, 1, 1, 2]), unit(2, new, "B-renumbered", [0, 4])]
    for cfg, rows in ((old, old_units), (new, new_units)):
        l10 = cfg.path_of("processed") / labels["l10_dir"]
        l10.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(rows), l10 / "free_units.parquet")
        (l10 / "run.json").write_text(json.dumps({"config_hash": cfg.hash, "recover_config_hash": "old-recovery"}))
    rows = []
    for row in old_units:
        vote = dict(old_base, query_id="Q6", votes=["several_glyphs"]*3, n_valid=3,
                    call_keys=["old-1", "old-2", "old-3"], verdict="several_glyphs")
        rows.append(suggestion(dict(row, label=None, origin="free", word_id=None), vote, {"A1": "o"}))
    pq.write_table(pa.Table.from_pylist(rows), prior / "suggestions.parquet")
    pq.write_table(pa.table({"label": ["A1"], "eva": ["o"]}), prior / "references.parquet")
    pq.write_table(pa.table({"kind": ["units"]}), prior / "calls.parquet")
    Image.new("RGB", (20, 20)).save(prior / "qa/reference.png")
    (prior / "run.json").write_text(json.dumps(dict(old_base, cache_only=False, l10_input_sha256={
        "free_units.parquet": sha256_file(old.path_of("processed") / "l10_reviewed/free_units.parquet")})))
    monkeypatch.setattr(delta, "l0_sha", lambda cfg: {"s1/test.tif": "same-scan"})
    def crops(cfg, lc, rows):
        assert [r["unit_id"] for r in rows] == ["A"]
        return {"A": Image.new("RGB", (20, 20))}
    monkeypatch.setattr(delta, "_crops", crops)
    monkeypatch.setattr("shutil.which", lambda cmd: "/mock/codex")
    dispatched = []
    def answer(self, prompt, image, schema):
        assert schema["required"] == ["Q1"]
        dispatched.append(prompt)
        return {"Q1": "A1"}, {}, "mock"
    monkeypatch.setattr(delta.Judge, "_codex_call", answer)
    meta = delta.run(new, old)
    summary = json.loads(meta.read_text())
    assert len(dispatched) == 3 and summary["answered_calls"] == 3
    assert summary["before_counts"] == {"several_glyphs": 2}
    assert summary["after_counts"] == {"several_glyphs": 1, "sta_member": 1}
    inherited, = [r for r in pq.read_table(meta.parent / "suggestions.parquet").to_pylist()
                  if r["unit_id"] == "B-renumbered"]
    assert inherited["votes"] == rows[1]["votes"] and inherited["call_keys"] == rows[1]["call_keys"]
    assert inherited["config_hash"] == new.hash and inherited["query_id"] == "Q6"
    replay = json.loads(delta.run(new, old, cache_only=True).read_text())
    assert replay["after_counts"] == summary["after_counts"] and len(dispatched) == 3


def test_unreviewed_reuses_only_exact_reviewed_masks_with_the_same_reference(tmp_path):
    import pytest
    cfg = Config({"pilot": [{"folio": "f"}], "paths": {"processed": "side"}}, tmp_path, tmp_path)
    processed = cfg.path_of("processed")
    l10, l11 = processed / "l10_reviewed", processed / "l11_reviewed"
    l10.mkdir(parents=True)
    l11.mkdir()
    cfg_hash = cfg.hash
    mask = dict(folio="f", cand_id="c", unit_id="reviewed", method="cc_projection", position=0,
                x_min=0, y_min=0, x_max=2, y_max=2, region_x0=0, region_y0=0, region_w=2, region_h=2,
                rle=[0, 4], config_hash=cfg_hash)
    pq.write_table(pa.Table.from_pylist([mask]), l10 / "free_units.parquet")
    base = dict(config_hash=cfg_hash, recover_config_hash="r", labels_config_hash="l", model="codex_exec:test")
    vote = dict(base, folio="f", unit_id="reviewed", origin="free", n_valid=3)
    pq.write_table(pa.Table.from_pylist([vote]), l11 / "suggestions.parquet")
    refs = dict(base, cache_only=False, unit_protocol_hash="protocol",
                l10_input_sha256={"free_units.parquet": sha256_file(l10 / "free_units.parquet")})
    (l11 / "run.json").write_text(json.dumps(refs))
    current = [dict(mask, unit_id="new"), dict(mask, unit_id="other", rle=[0, 1, 1, 2])]
    lc = {"model": {"repeats": 3}, "units": {"method": "cc_projection"}}
    reuse, changed, evidence = delta._reviewed_matches(cfg, lc, current, "protocol")
    assert reuse == {"new": vote}
    assert [r["unit_id"] for r in changed] == ["other"]
    assert evidence["suggestions.parquet"] == sha256_file(l11 / "suggestions.parquet")
    with pytest.raises(ValueError, match="different masks, model or reference"):
        delta._reviewed_matches(cfg, lc, current, "different")
