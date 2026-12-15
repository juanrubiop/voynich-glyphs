from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.recover.attach import Piece
from voynich_glyphs.recover.free_quality import cut_columns, rebuild_free_table, refine_candidate
from voynich_glyphs.recover.run import free_units
from voynich_glyphs.schema import load_schema, write_parquet


def policy():
    return dict(sections=["S"], min_span=1.4, min_piece_span=0.39, min_piece_area=0.12, smooth_px=1.0,
                valley_ratio=0.53, min_ink_above=0.25, fragment_area=0.1, fragment_span=0.64,
                host_area=0.25, min_inline_overlap=0.42, max_gap=0.17, min_lead=0.09)


def two_bodies():
    mask = np.ones((14, 30), bool)
    mask[:, 12:18] = False
    mask[9, 12:18] = True
    mask[3:9, 3:8] = mask[3:9, 21:26] = False
    return mask


def test_free_neck_cuts_two_bodies_but_preserves_crossbar_and_counter():
    mask = two_bodies()
    cuts = cut_columns(mask, 14, policy())
    assert len(cuts) == 1 and 12 <= cuts[0] < 18
    mask[9, 12:18] = False
    mask[0, 12:18] = True
    assert cut_columns(mask, 14, policy()) == []
    mask = np.ones((16, 40), bool)
    mask[2:-2, 4:-4] = False
    assert cut_columns(mask, 14, policy()) == []


def row(mask, x, y, uid, position):
    h, w = mask.shape
    return dict(cand_id="candidate", folio="f1r", method="cc_projection", position=position, unit_id=uid,
                layer_version="v", x_min=float(x), y_min=float(y), x_max=float(x+w), y_max=float(y+h),
                region_x0=x, region_y0=y, region_w=w, region_h=h, rle=rle.encode(mask), area=int(mask.sum()),
                axis_dx=1.0, axis_dy=0.0)


def pixels(rows):
    points = []
    for r in rows:
        y, x = np.where(rle.decode(r["rle"], (r["region_h"], r["region_w"])))
        points.extend(zip(y+r["region_y0"], x+r["region_x0"]))
    return sorted(points)


def test_free_join_is_inline_unique_and_conserves_coordinates():
    main = row(np.ones((11, 14), bool), 3, 10, "host", 0)
    chip = row(np.ones((2, 3), bool), 6, 7, "chip", 1)
    loose = row(np.ones((2, 2), bool), 28, 8, "free", 2)
    old = [main, chip, loose]
    merged = refine_candidate(old, 16, policy())
    assert len(merged) == 2 and merged[1]["unit_id"] == "free"
    assert pixels(merged) == pixels(old)
    other = row(np.ones((9, 15), bool), 3, -3, "other", 3)
    assert {r["unit_id"] for r in refine_candidate([*old, other], 16, policy())} == {"host", "chip", "free", "other"}


def test_incremental_free_table_matches_full_l10_with_tilted_stacks(tmp_path):
    base = Config.load("configs/pilot.yaml")
    src = Config({**base.data, "paths": {**base["paths"], "words": str(tmp_path)}}, base.path, base.root)
    cfg = Config({**src.data, "recover": {"free_segmentation": policy()}}, src.path, src.root)
    pq.write_table(pa.Table.from_pylist([
        dict(folio=f, illustration=s, locus_type="P0", w=28, rf_alignment="1:1", rf_native=["A1A1"])
        for f, s in (("f1r", "S"), ("f2r", "C"))]), tmp_path / "words.parquet")
    mask = np.zeros((150, 30), bool)
    mask[:14] = mask[-14:] = two_bodies()
    pieces = [Piece("p", f, 100, 54, mask) for f in ("f1r", "f2r")]
    rc = Config.load("configs/recover_reviewed.yaml").data
    old = free_units(src, rc, pieces, lossless=True)
    full = free_units(cfg, rc, pieces, lossless=True)
    # A paragraph's disconnected rows pull PCA vertical; neighbouring bodies now split across x.
    projected = lambda rs, folio: [r for r in rs if r["method"] == "cc_projection" and r["folio"] == folio]
    assert len(projected(full, "f1r")) > len(projected(old, "f1r"))
    assert pixels(projected(full, "f1r")) == pixels(projected(old, "f1r"))
    assert [r["unit_id"] for r in projected(full, "f2r")] == [r["unit_id"] for r in projected(old, "f2r")]
    src_file, dest_file = tmp_path / "old.parquet", tmp_path / "new.parquet"
    schema, _ = load_schema(Path("schemas/l10_free_units.v2.json"))
    write_parquet(old, schema, src_file)
    rebuild_free_table(cfg, src_file, dest_file, source_cfg=src)
    assert pq.read_table(dest_file).to_pylist() == full
