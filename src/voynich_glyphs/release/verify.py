"""Compare layer outputs from two checkouts, including inherited inputs and reviewed manuscript layers.

    python -m voynich_glyphs.release.verify --config configs/pilot.yaml --other scratch/clean-rebuild

Parquet tables are compared in row order, with the configured absolute tolerance for floats.
PNG maps are compared pixel by pixel and JSON files by content.
"""

from __future__ import annotations

import argparse
import filecmp
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from voynich_glyphs.config import Config
from voynich_glyphs.release.package import layer_paths


def _column_difference(a: pa.Array, b: pa.Array) -> float | str:
    if a.equals(b):
        return 0.0
    if pa.types.is_list(a.type):
        if not a.value_lengths().equals(b.value_lengths()):
            return "list lengths"
        return _column_difference(a.flatten(), b.flatten())
    if not pa.types.is_floating(a.type):
        return "values"
    if not a.is_null().equals(b.is_null()):
        return "nulls"
    x, y = a.to_numpy(zero_copy_only=False), b.to_numpy(zero_copy_only=False)
    different = (x != y) & ~(np.isnan(x) & np.isnan(y))
    if not different.any():
        return 0.0
    if not (np.isfinite(x[different]).all() and np.isfinite(y[different]).all()):
        return "non-finite values"
    return float(np.abs(x[different].astype(float) - y[different].astype(float)).max())


def compare_parquet(a: Path, b: Path, tol: float) -> tuple[str, str]:
    if filecmp.cmp(a, b, shallow=False):
        return "identical", ""
    ta, tb = pq.ParquetFile(a), pq.ParquetFile(b)
    if ta.schema_arrow != tb.schema_arrow:
        return "differs", "column names or types differ"
    if ta.metadata.num_rows != tb.metadata.num_rows:
        return "differs", f"rows {ta.metadata.num_rows} vs {tb.metadata.num_rows}"
    # Files can have different row group boundaries. Compare equally sized slices
    # without materializing either manuscript-wide edge or glyph table in memory.
    left, right = ta.iter_batches(), tb.iter_batches()
    ca, cb = next(left, None), next(right, None)
    worst, bad = 0.0, {}
    while ca is not None and cb is not None:
        count = min(ca.num_rows, cb.num_rows)
        for name, x, y in zip(ta.schema_arrow.names, ca.slice(0, count), cb.slice(0, count), strict=True):
            diff = _column_difference(x, y)
            if isinstance(diff, str):
                bad[name] = diff
            elif diff > tol:
                bad[name] = f"float diff {diff:.3g}"
            else:
                worst = max(worst, diff)
        ca = next(left, None) if ca.num_rows == count else ca.slice(count)
        cb = next(right, None) if cb.num_rows == count else cb.slice(count)
    if bad:
        return "differs", ", ".join(f"{name} ({detail})" for name, detail in bad.items())
    return ("identical", "") if worst == 0 else ("within tolerance", f"max float diff {worst:.3g}")


def compare_png(a: Path, b: Path) -> tuple[str, str]:
    if filecmp.cmp(a, b, shallow=False):
        return "identical", ""
    x = cv2.imread(str(a), cv2.IMREAD_UNCHANGED)
    y = cv2.imread(str(b), cv2.IMREAD_UNCHANGED)
    if x is None or y is None or x.shape != y.shape or x.dtype != y.dtype:
        return "differs", "unreadable or different shape or depth"
    d = int(np.abs(x.astype(np.int64) - y.astype(np.int64)).max())
    return ("identical", "same pixels, different encoding") if d == 0 else ("differs", f"max pixel diff {d}")


def _files(name: str, root: Path) -> dict[str, Path]:
    if root.is_file():
        return {root.name: root}
    paths = [*root.glob("*.parquet"), *root.glob("*.json")]
    if name == "l3":
        paths.extend((root / "maps").rglob("*.png"))
    if name == "l5":
        paths.extend((root / "faint").glob("*.parquet"))
        paths.extend((root / "faint").glob("*.json"))
    return {p.relative_to(root).as_posix(): p for p in paths if p.is_file()}


def compare_dirs(cfg: Config, other_root: Path, selected: list[str] | None = None) -> list[tuple[str, str, str]]:
    tol = float(cfg["release"]["verify"]["float_tolerance"])
    other = Config.load(other_root / cfg.path.relative_to(cfg.root), root=other_root)
    rows = []
    if cfg.hash != other.hash:
        rows.append(("pipeline config", "differs", f"{cfg.hash} vs {other.hash}"))
    layers, others = layer_paths(cfg), layer_paths(other)
    names = layers.keys() | others.keys()
    if selected:
        if unknown := set(selected) - names:
            raise ValueError(f"Unknown layers: {sorted(unknown)}")
        names = set(selected)
    for name in sorted(names):
        primary = _files(name, layers[name]) if name in layers else {}
        secondary = _files(name, others[name]) if name in others else {}
        if not primary and not secondary:
            rows.append((name, "missing", "no layer files in either checkout"))
        for rel in sorted(primary.keys() | secondary.keys()):
            fa, fb = primary.get(rel), secondary.get(rel)
            if fa is None or fb is None:
                result = ("missing", "from this checkout" if fa is None else "from other checkout")
            elif fa.suffix == ".parquet":
                result = compare_parquet(fa, fb, tol)
            elif fa.suffix == ".png":
                result = compare_png(fa, fb)
            else:
                result = ("identical" if json.loads(fa.read_bytes()) == json.loads(fb.read_bytes()) else "differs", "")
            rows.append((f"{name}/{rel}", *result))
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--other", required=True, help="root of the other checkout")
    ap.add_argument("--layer", action="append", help="compare only this layer (can be repeated)")
    ap.add_argument("--report", type=Path, help="output path (default: paths.qa/reproducibility.md)")
    args = ap.parse_args(argv)
    cfg = Config.load(args.config)
    rows = compare_dirs(cfg, Path(args.other).resolve(), args.layer)
    tol = cfg["release"]["verify"]["float_tolerance"]
    counts = Counter(status for _, status, _ in rows)
    summary = ", ".join(f"{n} {status}" for status, n in sorted(counts.items()))
    lines = ["# Reproducibility check", "",
             f"Compared config `{cfg.hash}` against `{args.other}` with an absolute float tolerance of {tol}.",
             f"Layers requested: {', '.join(args.layer) if args.layer else 'all configured layers'}.",
             "", summary, "", "| File | Status | Detail |", "|---|---|---|"]
    lines += [f"| {f} | {s} | {d} |" for f, s, d in rows]
    out = args.report or cfg.path_of("qa") / "reproducibility.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{out}: {summary}")
    return 0 if rows and all(s in ("identical", "within tolerance") for _, s, _ in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
