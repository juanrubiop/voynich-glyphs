from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.glyphs.run import load_tasks
from voynich_glyphs.strokes.run import page_bands


def test_five_word_ring_uses_page_settings_in_strokes_and_glyphs(tmp_path):
    cfg = Config.load(Path("configs/pilot.yaml"), root=tmp_path)
    cfg.data["diagram_text"] = {"folios": ["diagram"], "axis": {"min_ring_words": 5},
                                "circular_band": True, "reading_frame_model": True}
    cfg["glyphs"].update(readers=[], segment_merges=False)
    words, masks, edges = [], [], []
    for folio in ["diagram", "control"]:
        for i, theta in enumerate(np.linspace(0, 2 * np.pi, 5, endpoint=False)):
            x, y = round(100 + 50 * np.cos(theta)), round(100 + 50 * np.sin(theta))
            word_id = f"{folio}:{i}"
            words.append(dict(word_id=word_id, folio=folio, line_id=f"{folio}.1", locus_type="Cc",
                              x=x, y=y, w=8, h=8, polygon_x=[x, x + 7, x + 7, x],
                              polygon_y=[y, y, y + 7, y + 7]))
            masks.append(dict(word_id=word_id, folio=folio, source="S1", threshold=0.5,
                              x0=x, y0=y, w=8, h=8, rle=rle.encode(np.ones((8, 8), bool))))
            edges.append(dict(word_id=word_id, source="S1", threshold=0.5, pruned=True, edge_id=word_id,
                              node_a="a", node_b="b", path_x=[x + 2.5, x + 5.5], path_y=[y + 3.5, y + 3.5]))

    for folio in ["diagram", "control"]:
        bands = page_bands(cfg, folio, [w for w in words if w["folio"] == folio],
                           [m for m in masks if m["folio"] == folio])
        assert len(bands) == (5 if folio == "diagram" else 0)

    trans = [dict(reader="ZL", locus_id="diagram.1", word_index=0, sta_glyphs=["A1"], eva_first="o")]
    for key, name, rows in [("words", "words", words), ("ink", "masks", masks),
                            ("strokes", "edges", edges), ("transcriptions", "words", trans)]:
        out = cfg.path_of(key)
        out.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), out / f"{name}.parquet")

    tasks = load_tasks(cfg)
    assert len(tasks) == len(words)
    for task in tasks:
        if task.word["folio"] == "diagram":
            assert task.graph.mode == "circle_cw"
            assert task.graph.reading_frame_model
        else:
            assert [g.mode for g in task.graphs] == ["axis", "axis_reversed"]
            assert all(not g.reading_frame_model for g in task.graphs)
