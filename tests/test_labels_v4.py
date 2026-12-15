import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import labels_v4
from voynich_glyphs.config import Config


def test_composed_calls_resolve_all_votes_across_layers_and_preserve_slots(tmp_path):
    a, b = tmp_path / "v3", tmp_path / "quality"
    a.mkdir()
    b.mkdir()
    rows = [dict(call_key=f"k{i}", kind="units", repeat=i, n_queries=2, model="m", error=None)
            for i in range(3)]
    pq.write_table(pa.Table.from_pylist(rows[:2]), a / "calls.parquet")
    pq.write_table(pa.Table.from_pylist(rows[2:]), b / "calls.parquet")
    query = dict(call_keys=["k0", "k1", "k2"], model="m", query_id="Q2", votes=["A1"]*3, n_valid=3)
    calls = labels_v4._calls([query], [a, b], [], {"config_hash": "v4"}, 3)
    assert [r["repeat"] for r in calls] == [0, 1, 2]
    assert all(r["config_hash"] == "v4" and "cached" not in r for r in calls)
    with pytest.raises(ValueError, match="no evidence"):
        labels_v4._calls([query], [a], [], {}, 3)
    with pytest.raises(ValueError, match="panel"):
        labels_v4._calls([dict(query, query_id="Q3")], [a, b], [], {}, 3)
    with pytest.raises(ValueError, match="Incomplete"):
        labels_v4._calls([dict(query, n_valid=2)], [a, b], [], {}, 3)


def test_same_reference_and_plant_id_requires_same_s1_mask(tmp_path):
    def config(layer):
        p = tmp_path / layer
        p.mkdir()
        return Config({"paths": {"glyphs": layer}}, p, tmp_path)

    v3, v4 = config("before"), config("after")
    row = dict(unit_id="id", folio="f", word_id="w", method="RF", position=0, label="A1",
               x_min=1, y_min=1, x_max=3, y_max=3, region_x0=1, region_y0=1, region_w=2, region_h=2,
               rle=[0, 4], config_hash=v3.hash)
    def save(cfg, row):
        pq.write_table(pa.Table.from_pylist([row]), cfg.path_of("glyphs") / "units.parquet")
    save(v3, row)
    save(v4, dict(row, config_hash=v4.hash))
    labels_v4._reference_units(v4, v3, {"id"})
    save(v4, dict(row, rle=[0, 2, 1, 1], config_hash=v4.hash))
    with pytest.raises(ValueError, match="original L5 mask"):
        labels_v4._reference_units(v4, v3, {"id"})


def test_reviewed_delta_reuses_quality_original_and_unreviewed_pixels_before_judging(tmp_path):
    import json
    from voynich_glyphs.sources.http import sha256_file

    def pipeline(name):
        return Config(dict(pilot=[{"folio": "f"}], paths={"processed": name}), tmp_path, tmp_path)

    v3, quality, v4 = (pipeline(k) for k in ("v3", "quality", "v4"))
    def mask(cfg, uid, x):
        return dict(folio="f", cand_id="c", unit_id=uid, method="cc_projection", position=x,
                    x_min=x, y_min=0, x_max=x+2, y_max=2, region_x0=x, region_y0=0,
                    region_w=2, region_h=2, rle=[0, 4], config_hash=cfg.hash)

    def store(cfg, recovery, labels, uid, x):
        base = cfg.path_of("processed")
        stage, out = base / recovery, base / labels
        stage.mkdir(parents=True)
        out.mkdir()
        pq.write_table(pa.Table.from_pylist([mask(cfg, uid, x)]), stage / "free_units.parquet")
        stamp = dict(config_hash=cfg.hash, labels_config_hash="labels", recover_config_hash="recover", model="codex")
        vote = dict(stamp, origin="free", folio="f", unit_id=uid, n_valid=3)
        pq.write_table(pa.Table.from_pylist([vote]), out / "suggestions.parquet")
        meta = dict(stamp, unit_protocol_hash="p", l10_input_sha256={
            "free_units.parquet": sha256_file(stage / "free_units.parquet")})
        (out / "run.json").write_text(json.dumps(meta))
        return meta

    original = store(v3, "l10_reviewed", "l11_reviewed", "original", 1)
    store(quality, "l10_reviewed", "l11_reviewed", "quality", 2)
    store(v4, "l10", "l11", "unreviewed", 3)
    current = [mask(v4, f"v4-{x}", x) for x in range(1, 5)]
    lc = {"model": {"repeats": 3}, "units": {"method": "cc_projection"}}
    reuse, missing, changed, from_quality = labels_v4._match_free(
        v4, v3, quality, True, lc, "p", original, "l11_reviewed", "l10_reviewed", current)
    assert from_quality == 1
    assert {uid: vote["unit_id"] for uid, vote in reuse.items()} == {
        "v4-1": "original", "v4-2": "quality", "v4-3": "unreviewed"}
    assert set(changed) == {"v4-1", "v4-3", "v4-4"}
    assert [r["unit_id"] for r in missing] == ["v4-4"]
