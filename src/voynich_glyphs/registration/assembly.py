"""Assemble an L1 snapshot from checksummed registration tables in their native S1 frames."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from voynich_glyphs.config import Config
from voynich_glyphs.registration.model_tables import _link, write_lock
from voynich_glyphs.schema import load_schema, write_parquet

BOX_TABLES = ("box_pages", "box_lines", "boxes")
S2_TABLES = ("s2_pages", "s2_images", "s2_tiles")


def _read_pinned(path: Path, expected: str) -> list[dict]:
    # Hash and parse the same bytes, even if a source publishes a new generation during assembly.
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: SHA-256 {actual} does not match pin {expected}")
    return pq.read_table(pa.BufferReader(data)).to_pylist()


def _target(row: dict, bridge: str) -> tuple | None:
    if row.get("source_reader"):
        return (row["transcription_folio"], row["source_reader"], row["line_id"], row["source_word_index"])
    if row["it_locus_id"] is not None:
        return (row["transcription_folio"], bridge, row["it_locus_id"], row["it_word_index"])
    return None


def _geometry(row: dict) -> tuple:
    # L2 ids round the four S1 rectangle coordinates.
    return (row["folio"], *(round(row[k]) for k in ("x", "y", "w", "h")))


def _add_boxes(cfg: Config, rows: dict[str, list[dict]], names: list[str]) -> None:
    """Keep the per-source transforms and append validated model targets in their physical frames."""
    spec = cfg["registration"]["assembly"]
    pages = {p["folio"]: p for p in cfg["pilot"]}
    bridge = cfg["registration"]["boxes"]["bridge_reader"]
    targets = {_target(row, bridge) for row in rows["boxes"]}
    rects = {_geometry(row) for row in rows["boxes"]}
    next_index = Counter()
    for row in rows["boxes"]:
        next_index[row["folio"]] = max(next_index[row["folio"]], row["box_index"] + 1)

    chash, version = cfg.hash, cfg.layer_version("l1")
    for name in names:
        source = spec["sources"][name]
        src = Config.load(cfg.root / source["config"], root=cfg.root)
        src_hash = src.hash
        tables = {}
        for table in BOX_TABLES:
            data = _read_pinned(src.path_of("registration") / f"{table}.parquet", source["sha256"][table])
            # Select requested frames from the complete, checksummed supplement.
            unknown = {row["folio"] for row in data} - set(src.pilot_folios)
            if unknown:
                raise ValueError(f"{name}: unknown source frames {sorted(unknown)}")
            data = [row for row in data if row["folio"] in pages]
            for row in data:
                frame = row["folio"]
                if src.page(frame)["s1_image_id"] != pages[frame]["s1_image_id"]:
                    raise ValueError(f"{frame}: {name} has a different S1 frame")
                if row["config_hash"] != src_hash:
                    raise ValueError(f"{frame}: row does not match config for {name}")
                logical = pages[frame].get("transcription_folio", frame)
                if src.page(frame).get("transcription_folio", frame) != logical:
                    raise ValueError(f"{frame}: {name} has a different transcription folio")
                row.update(box_source=name, transcription_folio=logical, s1_image_id=pages[frame]["s1_image_id"],
                           source_config_hash=src_hash, config_hash=chash, layer_version=version)
            tables[table] = data
        counts = Counter(b["folio"] for b in tables["boxes"])
        page_counts = {r["folio"]: r["n_boxes"] for r in tables["box_pages"]}
        if (len(page_counts) != len(tables["box_pages"]) or counts.keys() - page_counts.keys()
                or any(counts[f] != n for f, n in page_counts.items())):
            raise ValueError(f"{name}: inconsistent page box counts")
        line_counts = Counter((b["folio"], b["line_id"]) for b in tables["boxes"])
        expected = {(r["folio"], r["line_id"]): r["n_boxes"] for r in tables["box_lines"]}
        if expected != line_counts or len(expected) != len(tables["box_lines"]):
            raise ValueError(f"{name}: inconsistent line box counts")
        seen_indices = set()
        for b in sorted(tables["boxes"], key=lambda r: (r["folio"], r["box_index"])):
            frame = b["folio"]
            source_index = (frame, b["box_index"])
            if source_index in seen_indices:
                raise ValueError(f"{name}: duplicate source box index {source_index}")
            seen_indices.add(source_index)
            key = _target(b, bridge)
            if (not b.get("source_reader") or b.get("source_word_index") is None
                    or not (b["line_id"] or "").startswith(b["transcription_folio"] + ".")):
                raise ValueError(f"{frame}: missing transcription identity in {name}")
            if key in targets:
                raise ValueError(f"{key}: additional source repeats a registered target")
            targets.add(key)
            rect = _geometry(b)
            if rect in rects:
                raise ValueError(f"{rect}: additional source repeats registered geometry")
            rects.add(rect)
            b["box_index"] = next_index[frame]
            next_index[frame] += 1
        for table in BOX_TABLES:
            rows[table].extend(tables[table])


def _collect(cfg: Config) -> dict[str, list[dict]]:
    spec = cfg["registration"]["assembly"]
    sources = spec["sources"]
    default = spec["default_source"]
    overrides = spec["page_sources"]
    unknown = overrides.keys() - set(cfg.pilot_folios)
    if unknown:
        raise ValueError(f"unknown page_sources: {sorted(unknown)}")
    rows = {name: [] for name in BOX_TABLES + S2_TABLES}
    box_source = {f: overrides.get(f, default) for f in cfg.pilot_folios}
    if set(box_source.values()) - sources.keys() or spec["s2_source"] not in sources:
        raise ValueError("unconfigured registration source")
    extra = spec.get("additional_box_sources", [])
    if (set(extra) - sources.keys() or len(set(extra)) != len(extra)
            or set(extra) & (set(box_source.values()) | {spec["s2_source"]})):
        raise ValueError("invalid or overlapping additional_box_sources")

    chash, version = cfg.hash, cfg.layer_version("l1")
    for name, source in sources.items():
        if name in extra:
            continue
        src = Config.load(cfg.root / source["config"], root=cfg.root)
        source_hash = src.hash
        hashes = source["sha256"]
        tables = BOX_TABLES + (S2_TABLES if name == spec["s2_source"] else ())
        for table in tables:
            source_rows = _read_pinned(src.path_of("registration") / f"{table}.parquet", hashes[table])
            by_folio = defaultdict(list)
            for row in source_rows:
                by_folio[row["folio"]].append(row)
            for page in cfg["pilot"]:
                frame = page["folio"]
                folio = page.get("transcription_folio", frame)
                if table in BOX_TABLES:
                    if box_source[frame] != name:
                        continue
                    if frame in overrides and table == "box_pages" and len(by_folio[folio]) != 1:
                        raise ValueError(f"{frame}: expected one {folio} page in {name}")
                elif not page.get("s2"):
                    continue
                elif table == "s2_pages" and len(by_folio[folio]) != 1:
                    raise ValueError(f"{frame}: expected one S2 page in {name}")

                if not by_folio[folio]:
                    continue
                if src.page(folio)["s1_image_id"] != page["s1_image_id"]:
                    raise ValueError(f"{frame}: {name} has a different S1 frame")
                for row in by_folio[folio]:
                    if row["config_hash"] != source_hash:
                        raise ValueError(f"{frame}: row does not match config for {name}")
                    rows[table].append(dict(row, folio=frame, s1_image_id=page["s1_image_id"],
                                            transcription_folio=folio, box_source=box_source[frame],
                                            source_config_hash=row["config_hash"], config_hash=chash,
                                            layer_version=version))
    if spec.get("relink_fitted"):
        from voynich_glyphs.registration.relink import relink_fitted

        changed = relink_fitted(rows["boxes"], cfg)
        linked = Counter((r["folio"], r["box_source"]) for r in rows["boxes"] if r["it_locus_id"] is not None)
        for row in rows["box_pages"]:
            row["n_linked"] = linked[row["folio"], row["box_source"]]
            key = row["folio"], row["box_source"]
            if key in changed:
                # Model line rows carry identity transforms. Update their locus membership while
                # preserving each pinned source and the original transforms of all fitted pages.
                current = {l["line_id"]: l for l in rows["box_lines"] if (l["folio"], l["box_source"]) == key}
                counts = Counter(b["line_id"] for b in rows["boxes"] if (b["folio"], b["box_source"]) == key)
                template = next(iter(current.values()))
                rows["box_lines"] = [l for l in rows["box_lines"] if (l["folio"], l["box_source"]) != key]
                rows["box_lines"].extend(dict(current.get(lid, template), line_id=lid, n_boxes=n)
                                         for lid, n in counts.items())
                row["n_lines"] = len(counts)
    if extra:
        _add_boxes(cfg, rows, extra)
    split_folios = {p["transcription_folio"] for p in cfg["pilot"] if "transcription_folio" in p}
    seen = {}
    for box in rows["boxes"]:
        if box["transcription_folio"] not in split_folios:
            continue
        key = _target(box, cfg["registration"]["boxes"]["bridge_reader"])
        if key is None:
            continue
        if key in seen and seen[key] != box["folio"]:
            raise ValueError(f"{key}: transcription target repeated across physical frames")
        seen[key] = box["folio"]
    return rows


def assemble(cfg: Config) -> None:
    """Validate every input, stage the six output tables, then activate the complete set together."""
    rows = _collect(cfg)
    l1 = cfg.path_of("registration")
    order = {f: i for i, f in enumerate(cfg.pilot_folios)}
    with write_lock(cfg):
        active = l1 / ".assembled-current"
        previous = active.resolve() if active.is_symlink() else None
        new = Path(tempfile.mkdtemp(prefix=".assembled-", dir=l1)).resolve()
        try:
            for name, table_rows in rows.items():
                schema, _ = load_schema(cfg.path_of("schemas") / f"l1_{name}.v2.json")
                # Fitted and model boxes have different optional fields in the union schema.
                optional = [field.name for field in schema if field.nullable]
                for row in table_rows:
                    for column in optional:
                        row.setdefault(column, None)
                table_rows.sort(key=lambda r: order[r["folio"]])
                write_parquet(table_rows, schema, new / f"{name}.parquet", group_by="folio")
            (new / "run.json").write_text(json.dumps({
                "layer_version": cfg.layer_version("l1"), "config_hash": cfg.hash,
                "sources": cfg["registration"]["assembly"]["sources"],
            }, indent=2) + "\n")
            for file in new.iterdir():
                dest = l1 / file.name
                if dest.exists() and (not dest.is_symlink() or dest.readlink() != Path(active.name) / file.name):
                    raise ValueError(f"{dest} belongs to another L1 writer")
            for file in new.iterdir():
                _link(l1 / file.name, Path(active.name) / file.name)
            _link(active, Path(new.name))
        finally:
            if active.resolve() != new:
                shutil.rmtree(new)
        if previous is not None:
            shutil.rmtree(previous)
