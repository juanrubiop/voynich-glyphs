import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from voynich_glyphs.config import Config
from voynich_glyphs.sources.http import sha256_file
from voynich_glyphs.viewer import reviewed


def _script(path):
    return json.loads(path.read_text().split(" = ", 1)[1].removesuffix(";\n"))


def test_reviewed_demo_selects_actual_ink_and_keeps_model_suggestions_separate(tmp_path, monkeypatch):
    cfg = Config({"paths": {"processed": ".", "words": "l2"},
                  "pilot": [{"folio": f, "s1_image_id": "scan"} for f in ("f1r", "f1v")]},
                 tmp_path / "cfg.yaml", tmp_path)
    settings = Config.load("configs/viewer_manuscript_v3.yaml").data["viewer"]
    l2, l10, l11 = (tmp_path / d for d in ("l2", "l10_reviewed", "l11_reviewed"))
    for d in (l2, l10, l11):
        d.mkdir()
    # The ink fills the right column, so the packed mask must start one S1 pixel farther right.
    mask = dict(folio="f1r", region_x0=1, region_y0=2, region_w=2, region_h=2, rle=[2, 2],
                x_min=2, y_min=2, x_max=3, y_max=4)
    word = dict(mask, word_id="w", label="A1", family="A", recovered_px=2)
    word_units = [dict(word, unit_id=m, method=m) for m in ("RF", "ZL", "cc", "retained_word_ink")]
    word_units += [dict(word, word_id="v", unit_id="fallback", method="cc", label=None, family=None)]
    pq.write_table(pa.Table.from_pylist(word_units), l10 / "units.parquet")
    words = [dict(folio="f1r", word_id=wid, it_word="x", line_id="f1r.1",
                  rf_words=["x"], gc_words=["x"], zl_words=["x"]) for wid in ("w", "v")]
    pq.write_table(pa.Table.from_pylist(words), l2 / "words.parquet")
    free = [dict(mask, cand_id="candidate", unit_id=m, method=m) for m in ("cc", "cc_projection", "folio_number")]
    pq.write_table(pa.Table.from_pylist(free), l10 / "free_units.parquet")
    # A two-column proposal retains its left column in reader masks; the right column became free.
    route = dict(mask, rle=[0, 4], cand_id="candidate", recipient="w", reader_px=2, free_px=2, part_hash="part")
    pq.write_table(pa.Table.from_pylist([route]), l10 / "attachment_routes.parquet")
    suggestions = [dict(folio="f1r", unit_id="cc_projection", suggested_sta="A1", suggested_eva="a",
                        verdict="A1", origin="free"),
                   dict(folio="f1r", unit_id="RF", suggested_sta="B1", suggested_eva="b",
                        verdict="B1", origin="planted")]
    pq.write_table(pa.Table.from_pylist(suggestions), l11 / "suggestions.parquet")
    (l10 / "run.json").write_text(json.dumps({"config_hash": cfg.hash}))
    pins = {f: sha256_file(l10 / f) for f in ("run.json", "free_units.parquet")}
    (l11 / "run.json").write_text(json.dumps(dict(config_hash=cfg.hash, recover_config_hash="r",
                                  labels_config_hash="l", l10_input_sha256=pins)))
    monkeypatch.setattr(reviewed, "load_s1", lambda *_: np.zeros((8, 8, 3), dtype=np.uint8))
    monkeypatch.setattr(reviewed, "sta_to_eva", lambda _: {"A1": "a"})

    result = reviewed.build_reviewed(cfg, settings)
    assert result.is_file()
    assert _script(result.parent / "catalog.js")["folios"] == cfg.pilot_folios
    first, empty = [_script(result.parent / "pages" / f"{n}.js") for n in (0, 1)]
    assert empty["units"] == [] and first["scan"] == empty["scan"]
    assert (result.parent / first["scan"]).is_file()
    assert len(first["attached"]) == 1 and first["attached"][0]["runs"] == [0, 2, 2]
    units = {u["id"]: u for u in first["units"]}
    assert set(units) == {"RF", "fallback", "retained_word_ink", "cc_projection", "folio_number"}
    assert units["RF"]["recovered"] == 2 and units["RF"]["label"] == "A1"
    assert units["RF"]["box"] == [2, 2, 1, 2] and units["RF"]["runs"] == [0, 2]
    assert units["cc_projection"]["suggestion"] == "A1" and "label" not in units["cc_projection"]
    assert units["folio_number"]["kind"] == "folio_number" and "suggestion" not in units["RF"]
    (l10 / "run.json").write_text("{}")
    with pytest.raises(ValueError, match="L11 input mismatch"):
        reviewed.build_reviewed(cfg, settings)
