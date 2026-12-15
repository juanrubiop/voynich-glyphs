import pyarrow as pa
import pyarrow.parquet as pq

from voynich_glyphs.config import Config
from voynich_glyphs.release import verify


def test_reencoded_lists_compare_across_row_groups(tmp_path):
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    table = pa.table({"value": [[0.25], None, [], [float("nan"), 1.0], [float("inf")]]})
    pq.write_table(table, a, row_group_size=1)
    pq.write_table(table, b, row_group_size=3)
    assert verify.compare_parquet(a, b, 0) == ("identical", "")

    changed = pa.table({"value": [[0.25], [], None, [float("nan"), 1.0], [float("inf")]]})
    pq.write_table(changed, b)
    assert verify.compare_parquet(a, b, 0)[0] == "differs"


def test_null_and_nan_are_distinct(tmp_path):
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    pq.write_table(pa.table({"f": [None, 0.0]}), a)
    pq.write_table(pa.table({"f": [float("nan"), 0.0]}), b)
    assert verify.compare_parquet(a, b, 1e-9)[0] == "differs"


def test_comparison_resolves_inherited_paths_and_checks_both_file_lists(tmp_path, monkeypatch):
    cfg_text = """
paths:
  processed: data/v3
  l0_manifest: data/previous/l0/sources.parquet
  registration: data/v3/l1
release:
  verify: {float_tolerance: 1.0e-9}
"""
    current, other = tmp_path / "current", tmp_path / "other"
    for root in (current, other):
        (root / "data/previous/l0").mkdir(parents=True)
        (root / "data/v3/l1/.assembled-private").mkdir(parents=True)
        (root / "config.yaml").write_text(cfg_text)
        pq.write_table(pa.table({"id": [1]}), root / "data/previous/l0/sources.parquet")
        (root / "data/v3/l1/run.json").write_text("{}")
    (other / "data/v3/l1/.assembled-private/old.json").write_text("{}")
    (other / "data/v3/l1/extra.json").write_text("{}")
    monkeypatch.setattr(verify, "layer_paths", lambda cfg: {
        "l0": cfg.path_of("l0_manifest"), "l1": cfg.path_of("registration"),
        "l11_reviewed": cfg.path_of("processed") / "l11_reviewed",
    })
    cfg = Config.load(current / "config.yaml", root=current)
    rows = verify.compare_dirs(cfg, other)
    assert rows == [
        ("l0/sources.parquet", "identical", ""),
        ("l1/extra.json", "missing", "from this checkout"),
        ("l1/run.json", "identical", ""),
        ("l11_reviewed", "missing", "no layer files in either checkout"),
    ]
