"""Combined QA index (L7): one summary row per pilot page across layers, layer provenance, and links to the
per-layer reports and notes. All figures are proxies (SPEC section 8)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from voynich_glyphs.config import Config

# (layer, table path key, file) whose provenance columns are checked
LAYER_TABLES = [
    ("L0", "l0_manifest", None),
    ("transcriptions", "transcriptions", "words.parquet"),
    ("transcriptions", "transcriptions", "lines.parquet"),
    *[("L1", "registration", f"{name}.parquet") for name in
      ("box_pages", "box_lines", "boxes", "s2_pages", "s2_images", "s2_tiles")],
    ("L2", "words", "words.parquet"),
    ("L3", "ink", "maps.parquet"),
    ("L3", "ink", "masks.parquet"),
    *[("L4", "strokes", f"{name}.parquet") for name in ("graphs", "nodes", "edges", "strokes")],
    ("L5", "glyphs", "units.parquet"),
    ("L5", "glyphs", "words.parquet"),
    ("L6", "agreement", "positions.parquet"),
    ("L6", "agreement", "words.parquet"),
]


def _table(cfg: Config, key: str, name: str | None, columns=None):
    p = cfg.path_of(key) if name is None else cfg.path_of(key) / name
    return pq.read_table(p, columns=columns).to_pylist() if p.exists() else []


def _arrow(cfg: Config, key: str, name: str | None, columns, filters=None):
    p = cfg.path_of(key) if name is None else cfg.path_of(key) / name
    return pq.read_table(p, columns=columns, filters=filters) if p.exists() else None


def _pct(a, b):
    return f"{100 * a / b:.1f}%" if b else "-"


def write(cfg: Config) -> Path:
    out: list[str] = []
    w = out.append
    assembly = cfg["registration"].get("assembly")
    w("# Manuscript QA index" if assembly else "# Pilot QA index")
    w("")
    w(f"Config hash `{cfg.hash}`. Each row describes a configured page in its S1 frame. "
      "All quality measurements are proxies (SPEC section 8).")
    w("")
    reports = ["transcriptions", "registration", "words", "ink", "strokes", "glyphs"]
    w("Layer reports: " + ", ".join(f"[{name}]({name}/report.md)" for name in reports) + ".")
    w("")
    w("## Provenance")
    w("")
    w("| layer | table | rows | layer_version | config_hash |")
    w("|---|---|---|---|---|")
    expected = {}
    if assembly:
        # The default L1 source also owns the shared L0/transcription inputs of the manuscript assembly.
        src = Config.load(cfg.root / assembly["sources"][assembly["default_source"]]["config"], root=cfg.root)
        for key in ("l0_manifest", "transcriptions"):
            if key in src["paths"] and cfg.path_of(key).resolve() == src.path_of(key).resolve():
                expected[key] = src.hash
    wrong, missing = [], []
    for layer, key, name in LAYER_TABLES:
        path = cfg.path_of(key) if name is None else cfg.path_of(key) / name
        versions, hashes = set(), set()
        count = 0
        if path.is_file():
            for batch in pq.ParquetFile(path).iter_batches(columns=["layer_version", "config_hash"]):
                versions.update(batch.column(0).unique().to_pylist())
                hashes.update(batch.column(1).unique().to_pylist())
                count += batch.num_rows
            if count and hashes != {expected.get(key, cfg.hash)}:
                wrong.append(str(path.name) + f" ({layer})")
        else:
            missing.append(f"{path.name} ({layer})")
        w(f"| {layer} | {path.name} | {count} | {', '.join(sorted(versions))} | {', '.join(sorted(hashes))} |")
    w("")
    if expected:
        names = ", ".join(f"{key} `{value}`" for key, value in expected.items())
        w(f"Shared inputs retain their source config hashes: {names}.")
    if wrong:
        w("Unexpected config hashes: " + ", ".join(wrong) + ".")
    if missing:
        w("Missing tables: " + ", ".join(missing) + ".")
    if not wrong and not missing:
        w("All listed tables carry their expected config hashes.")
    w("")

    lines = _table(cfg, "transcriptions", "lines.parquet", ["reader", "folio", "hand", "language", "illustration"])
    meta = {}
    for r in lines:
        if r["reader"] == "ZL":
            meta.setdefault(r["folio"], (r["hand"], r["language"], r["illustration"]))
    boxp = defaultdict(list)
    for r in _table(cfg, "registration", "box_pages.parquet"):
        boxp[r["folio"]].append(r)
    s2p = {r["folio"]: r for r in _table(cfg, "registration", "s2_pages.parquet")}
    words = _table(cfg, "words", "words.parquet", ["folio", "zl_alignment", "gc_alignment", "rf_alignment", "snapped"])
    wp = defaultdict(lambda: [0, 0, 0, 0, 0])
    for r in words:
        s = wp[r["folio"]]
        s[0] += 1
        s[1] += r["zl_alignment"] == "1:1"
        s[2] += r["gc_alignment"] == "1:1"
        s[3] += r["rf_alignment"] == "1:1"
        s[4] += r["snapped"]
    nsweep = len(cfg["strokes"]["persistence"]["sweep"])
    ep = defaultdict(lambda: [0, 0])
    edges = _arrow(cfg, "strokes", "edges.parquet", ["folio", "persist_n"],
                   [("source", "=", "S1"), ("pruned", "=", True),
                    ("threshold", "=", float(cfg["strokes"]["qa"]["compare_threshold"]))])
    if edges is not None:
        for f, pn in zip(edges.column("folio").to_pylist(), edges.column("persist_n").to_pylist()):
            ep[f][0] += 1
            ep[f][1] += pn == nsweep
    agree = defaultdict(lambda: [0, 0])
    for r in _table(cfg, "agreement", "words.parquet"):
        if r["method_b"] == "all":
            agree[r["folio"]][0] += r["n_a"]
            agree[r["folio"]][1] += r["n_same_family"]
    maps = defaultdict(int)
    for r in _table(cfg, "ink", "maps.parquet", ["folio"]):
        maps[r["folio"]] += 1

    w("## Per page")
    w("")
    w("| folio | $H | $L | $I | boxes | box scale | box coverage | S2 field CV px | L2 words | 1:1 ZL / GC / RF | "
      "snapped | ink maps | L4 edges | persistent | all readers agree |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for p in cfg["pilot"]:
        f = p["folio"]
        h, lang, ill = meta.get(p.get("transcription_folio", f), (None, None, None))
        registrations = boxp[f]
        scale = " / ".join(f"{b['scale']:.3f}" for b in registrations) or "-"
        coverage = " / ".join(f"{b['coverage_word_median']:.2f}" if b.get("coverage_word_median") is not None
                              else "-" for b in registrations) or "-"
        boxes = sum(b["n_boxes"] for b in registrations)
        residual = s2p.get(f, {}).get("field_cv_median_px")
        cv = f"{residual:.2f}" if residual is not None else "-"
        n, z, g, rr, sn = wp.get(f, [0, 0, 0, 0, 0])
        ne, npers = ep.get(f, [0, 0])
        na, nall = agree.get(f, [0, 0])
        w(f"| {f} | {h or '-'} | {lang or '-'} | {ill or '-'} | {boxes} | "
          f"{scale} | {coverage} | {cv} | {n} | {_pct(z, n)} / {_pct(g, n)} / {_pct(rr, n)} | {_pct(sn, n)} | "
          f"{maps.get(f, 0)} | {ne} | {_pct(npers, ne)} | {_pct(nall, na)} |")
    w("")
    w("Columns: box coverage = median ink inside / around the registered boxes; S2 field CV = cross-validated "
      "error of the S2 residual field (median); 1:1 = share of word boxes aligned one-to-one with each reader; "
      f"persistent = S1 pruned edges surviving all {nsweep} thresholds; all readers agree = glyph positions where "
      "ZL, GC and RF coincide in geometry and STA family.")
    w("")
    notes = sorted((cfg.root / "qa" / "notes").glob("*.md"))
    w("## Notes")
    w("")
    for n in notes:
        w(f"- `qa/notes/{n.name}`")
    path = cfg.path_of("qa") / "index.md"
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path
