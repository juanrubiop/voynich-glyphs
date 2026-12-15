"""Unit tests for the release verifier and the RLE/table comparison it relies on."""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import cv2

from voynich_glyphs.release.verify import compare_parquet, compare_png


def _write(path, **cols):
    pq.write_table(pa.table(cols), path)


def test_parquet_identical_tolerance_and_differences(tmp_path):
    a, b, c, d = (tmp_path / f"{n}.parquet" for n in "abcd")
    base = dict(id=["x", "y"], n=[1, 2], v=[0.5, float("nan")], l=[[1.0, 2.0], [3.0]])
    _write(a, **base)
    _write(b, **base)
    assert compare_parquet(a, b, 1e-9)[0] == "identical"
    _write(c, **dict(base, v=[0.5 + 1e-12, float("nan")]))
    assert compare_parquet(a, c, 1e-9)[0] == "within tolerance"
    _write(d, **dict(base, n=[1, 3], l=[[1.0, 2.5], [3.0]]))
    status, detail = compare_parquet(a, d, 1e-9)
    assert status == "differs" and "n" in detail and "l" in detail


def test_png_compare(tmp_path):
    img = (np.arange(100, dtype=np.uint16).reshape(10, 10) * 600)
    cv2.imwrite(str(tmp_path / "a.png"), img)
    cv2.imwrite(str(tmp_path / "b.png"), img)
    img2 = img.copy()
    img2[0, 0] += 1
    cv2.imwrite(str(tmp_path / "c.png"), img2)
    assert compare_png(tmp_path / "a.png", tmp_path / "b.png")[0] == "identical"
    assert compare_png(tmp_path / "a.png", tmp_path / "c.png") == ("differs", "max pixel diff 1")
