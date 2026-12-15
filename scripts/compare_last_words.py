"""Verify an append-only unit table and compare its reader identities to reviewed L10."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from scripts.compare_manuscript import summarize
from scripts.faint_verify import unit_row, write_csv
from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.images import load_s1
from voynich_glyphs.last_word_cuts import foreign_mask, page_claims
from voynich_glyphs.schema import TableWriter, to_table
from voynich_glyphs.sources.http import sha256_file

STAGES = ("cuts", "placement", "paint", "located")


def identity(row):
    return row["reader"], row["locus_id"], int(row["word_index"])


def read_csv(path):
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def validated_source(cfg):
    p = cfg["last_words"]
    source = Config.load(cfg.root / p["source_config"], root=cfg.root)
    directory = source.path_of("processed")
    if directory.resolve() == cfg.path_of("processed").resolve():
        raise ValueError("side build requires a separate directory")
    for filename, digest in p["source_sha256"].items():
        if sha256_file(directory / filename) != digest:
            raise ValueError(f"{filename}: baseline input changed")
    return source


def check_units(rows, missing, links, physical, chash):
    """Match actual mask rows to reviewed gaps and their individual L2 or placement links."""
    keys, ids = set(), set()
    for u in rows:
        key = u["method"], u["locus_id"], u["reader_word_index"]
        owner = u["folio"], u["word_id"], *key
        if key not in missing or owner not in links or missing[key]["folio"] != physical[u["folio"]]:
            raise ValueError(f"{owner}: no matching missing token and placement")
        if u["config_hash"] != chash or not u["hypothesis_source"] or u["unit_id"] in ids:
            raise ValueError(f"{owner}: stale, untraceable or duplicate unit")
        counts = u["rle"]
        if (
            min(counts, default=-1) < 0
            or rle.area(counts) != u["area"]
            or not u["area"]
            or sum(counts) != u["region_w"] * u["region_h"]
        ):
            raise ValueError(f"{owner}: invalid unit mask")
        mask = rle.decode(counts, (u["region_h"], u["region_w"]))
        ys, xs = np.nonzero(mask)
        ox, oy = u["region_x0"], u["region_y0"]
        bounds = (ox + xs.min(), oy + ys.min(), ox + xs.max() + 1, oy + ys.max() + 1)
        if bounds != tuple(u[c] for c in ("x_min", "y_min", "x_max", "y_max")):
            raise ValueError(f"{owner}: bounding box differs from mask")
        keys.add(key)
        ids.add(u["unit_id"])
    return keys


def append_units(before, after, rows, recover_hash):
    """Preserve each v3 row, including its original provenance. Verify the persisted copy."""
    baseline = pq.ParquetFile(before)
    schema = baseline.schema_arrow
    additions = to_table(
        [
            {k: u[k] for k in schema.names if k not in ("recover_config_hash", "recovered_px")}
            | {"recover_config_hash": recover_hash, "recovered_px": 0}
            for u in rows
        ],
        schema,
    )
    with TableWriter(after, schema) as writer:
        for i in range(baseline.num_row_groups):
            table = baseline.read_row_group(i)
            if pc.any(pc.is_in(table["unit_id"], value_set=additions["unit_id"])).as_py():
                raise ValueError("a proposed unit ID already belongs to v3")
            writer.write(table)
        writer.write(additions)
    saved = pq.ParquetFile(after)
    if saved.metadata.num_rows != baseline.metadata.num_rows + len(rows) or saved.schema_arrow != schema:
        raise ValueError("incorrect combined unit table schema or length")
    # TableWriter omits empty row groups.
    j = 0
    for i in range(baseline.num_row_groups):
        table = baseline.read_row_group(i)
        if table.num_rows:
            if not saved.read_row_group(j).equals(table):
                raise ValueError(f"baseline row group {i} changed in the side build")
            j += 1
    if len(rows) and not saved.read_row_group(j).equals(additions):
        raise ValueError("new units changed on write")
    return baseline.metadata.num_rows


def gained_words(source, units, chash):
    """Count complete and partial STA sequences independently of binary word coverage."""
    groups = defaultdict(list)
    for u in units:
        groups[u["method"], u["locus_id"], u["reader_word_index"]].append(u)
    words = (
        pq.read_table(
            source.path_of("transcriptions") / "words.parquet",
            columns=["reader", "locus_id", "word_index", "sta_glyphs"],
            filters=[("locus_id", "in", list({key[1] for key in groups}))],
        ).to_pylist()
        if groups
        else []
    )
    targets = {identity(w): w["sta_glyphs"] for w in words}
    report = []
    for key, us in sorted(groups.items()):
        us.sort(key=lambda u: u["position"])
        word_ids = {u["word_id"] for u in us}
        positions = [u["position"] for u in us]
        labels = [u["label"] for u in us]
        target = targets[key]
        if len(word_ids) != 1 or len(positions) != len(set(positions)):
            raise ValueError(f"{key}: competing supplemental word or repeated position")
        complete = labels == target
        if not complete and any(
            pos < 0 or pos >= len(target) or target[pos] != label for pos, label in zip(positions, labels)
        ):
            raise ValueError(f"{key}: partial cut positions disagree with reader sequence")
        report.append(
            dict(
                config_hash=chash,
                reader=key[0],
                locus_id=key[1],
                word_index=key[2],
                physical_folio=us[0]["folio"],
                word_id=us[0]["word_id"],
                units=len(us),
                expected_units=len(target),
                sequence="complete" if complete else "partial",
                positions=" ".join(map(str, positions)),
                hypothesis_source=us[0]["hypothesis_source"],
            )
        )
    return report


def collect_links(cfg, source, missing):
    directory = cfg.path_of("processed")
    readers = cfg["glyphs"]["readers"]
    cols = ["folio", "word_id", "x", "y", "w", "h", "box_x", "box_y", "box_w", "box_h"]
    for rd in readers:
        cols.extend(rd.lower() + field for field in ("_locus_id", "_word_indices"))
    words, links = {}, set()
    for w in pq.read_table(source.path_of("words") / "words.parquet", columns=cols).to_pylist():
        words[w["word_id"]] = w
        for rd in readers:
            locus = w[rd.lower() + "_locus_id"]
            for idx in w[rd.lower() + "_word_indices"]:
                if (rd, locus, idx) in missing:
                    links.add((w["folio"], w["word_id"], rd, locus, idx))
    placed = read_csv(directory / "placement/placements.csv")
    old_ids = set(words)
    for p in placed:
        f, wid = p["folio"], p["word_id"]
        key = identity(p)
        if wid in old_ids or p["config_hash"] != cfg.hash or key not in missing:
            raise ValueError(f"{wid}: stale or invalid supplemental placement")
        x, y, x1, y1 = [float(p[k]) for k in ("x0", "y0", "x1", "y1")]
        bounds = dict(folio=f, x=x, box_x=x, y=y, box_y=y, w=x1 - x, box_w=x1 - x, h=y1 - y, box_h=y1 - y)
        if words.setdefault(wid, bounds) != bounds or x >= x1 or y >= y1:
            raise ValueError(f"{wid}: inconsistent placement bounds")
        if (f, wid, *key) in links:
            raise ValueError(f"{wid}: duplicate supplemental link")
        links.add((f, wid, *key))
    return words, links


def sheets_and_ownership(cfg, source, rows, words, out):
    """Show every reader partition on S1, count its overlap with existing and new foreign owners."""
    from PIL import Image, ImageDraw

    groups = defaultdict(list)
    for u in rows:
        groups[u["folio"], u["word_id"], u["method"]].append(u)
    panels = []
    p = cfg["last_words"]["sheets"]
    out.mkdir(parents=True, exist_ok=True)
    index = []
    distinct_ink = distinct_new_ink = 0
    for folio in sorted({k[0] for k in groups}):
        rgb = load_s1(source, folio)
        claims = page_claims(source, folio)
        all_foreign = claims + [u for u in rows if u["folio"] == folio]
        page_ink, page_new_ink = set(), set()
        for (f, wid, rd), us in sorted(groups.items()):
            if f != folio:
                continue
            us.sort(key=lambda u: u["position"])
            first = us[0]
            filename = f"cuts-{len(index) // p['rows_per_sheet'] + 1:02}.png"
            shared = 0
            for u in us:
                x, y, w, h = [u["region_" + k] for k in ("x0", "y0", "w", "h")]
                if x < 0 or y < 0 or x + w > rgb.shape[1] or y + h > rgb.shape[0]:
                    raise ValueError(f"{wid}: mask outside physical S1 frame")
                bounds = (x, y, x + w, y + h)
                foreign = foreign_mask(all_foreign, wid, bounds)
                ink = rle.decode(u["rle"], (h, w))
                shared += np.count_nonzero(ink & foreign)
                # With a sentinel owner, include baseline masks of the target word itself.
                existing = foreign_mask(claims, "", bounds)
                for mask, pixels in ((ink, page_ink), (ink & ~existing, page_new_ink)):
                    ys, xs = np.nonzero(mask)
                    pixels.update(((ys + y) * rgb.shape[1] + xs + x).tolist())
            if shared:
                raise ValueError(f"{wid}: {shared} pixels overlap another word, free unit or archive")
            panels.append(unit_row(rgb, words[wid], us, p["crop_pad"], cfg["glyphs"]["qa"]["tile_px"]))
            index.append(
                dict(
                    config_hash=cfg.hash,
                    item=len(index) + 1,
                    sheet=filename,
                    folio=f,
                    word_id=wid,
                    reader=rd,
                    locus_id=first["locus_id"],
                    word_indices=" ".join(map(str, sorted({u["reader_word_index"] for u in us}))),
                    source=first["hypothesis_source"],
                    labels=" ".join(u["label"] for u in us),
                    units=len(us),
                    area=sum(u["area"] for u in us),
                    foreign_pixels=int(shared),
                )
            )
        distinct_ink += len(page_ink)
        distinct_new_ink += len(page_new_ink)
    width, height = p["panel_width"], p["panel_height"]
    per = p["rows_per_sheet"]
    caption_height = cfg["glyphs"]["qa"]["tile_px"] // 2
    for i in range(0, len(index), per):
        entries = index[i : i + per]
        canvas = Image.new("RGB", (3 * width, caption_height + (height + caption_height) * len(entries)), "white")
        draw = ImageDraw.Draw(canvas)
        for j, title in enumerate(("S1 with placement", "Glyph hypotheses on S1", "Assigned pixels")):
            draw.text((j * width, 0), title, fill="black")
        for j, row in enumerate(entries):
            top = caption_height + j * (height + caption_height)
            draw.text(
                (0, top),
                f"{row['item']}   {row['locus_id']} [{row['word_indices']}]   "
                f"{row['reader']}   {row['labels']}   {row['source']}",
                fill="black",
            )
            for k, panel in enumerate(panels[i + j]):
                panel.thumbnail((width, height), Image.Resampling.LANCZOS)
                canvas.paste(panel, (k * width, top + caption_height))
        canvas.save(out / entries[0]["sheet"])
    write_csv(
        out / "index.csv",
        index,
        list(index[0]) if index else ["config_hash", "sheet", "folio", "word_id", "reader"],
    )
    return index, distinct_ink, distinct_new_ink


def compare_last_words(cfg):
    source = validated_source(cfg)
    root = cfg.path_of("processed")
    old = source.path_of("processed") / cfg["last_words"]["source_build"]
    recover_hash = json.loads((old / "run.json").read_text())["recover_config_hash"]
    baseline = summarize(source, recover_dir=old, recover_hash=recover_hash)
    missing = {identity(r): r for r in baseline["missing_words"]}
    snapshot = read_csv(source.path_of("processed") / "comparison_l10/missing_words.csv")
    if {identity(r): r["reason"] for r in snapshot if r["build"] == old.name} != {
        k: r["reason"] for k, r in missing.items()
    }:
        raise ValueError("saved inventory differs from the current transcription comparison")
    words, links = collect_links(cfg, source, missing)
    physical = {p["folio"]: p.get("transcription_folio", p["folio"]) for p in source["pilot"]}
    additions = []
    for stage in STAGES:
        units = pq.read_table(root / stage / "units.parquet").to_pylist()
        donor_variant = "reviewed_same_box_reader_prefix"
        refs = {e for u in units if u["hypothesis_source"] != donor_variant for e in u["edge_ids"]}
        if refs:
            edges = pq.read_table(root / stage / "edges.parquet", columns=["edge_id", "config_hash"])
            if refs - set(edges["edge_id"].to_pylist()) or set(edges["config_hash"].to_pylist()) != {cfg.hash}:
                raise ValueError(f"{stage}: dangling or stale supplemental graph edges")
        for u in units:
            if u["hypothesis_source"] == donor_variant:
                ids = u["edge_ids"]
                edges = pq.read_table(
                    source.path_of("strokes") / "edges.parquet",
                    filters=[
                        ("folio", "=", u["folio"]),
                        ("word_id", "=", u["word_id"]),
                        ("pruned", "=", True),
                        ("edge_id", "in", ids),
                    ],
                    columns=["edge_id", "config_hash"],
                )
                if set(ids) != set(edges["edge_id"].to_pylist()) or set(edges["config_hash"].to_pylist()) != {
                    source.hash
                }:
                    raise ValueError(f"{u['unit_id']}: invalid inherited graph edge")
        additions.extend(units)
    gained = check_units(additions, missing, links, physical, cfg.hash)
    gained_rows = gained_words(source, additions, cfg.hash)
    decisions = {}
    for stage in ("cuts", "placement", "audit"):
        for row in read_csv(root / stage / "decisions.csv"):
            key = identity(row)
            if key not in missing or row["config_hash"] != cfg.hash:
                raise ValueError(f"{stage}: stale decision for {key}")
            decisions[stage, key] = row
    if any(decisions.get(("audit", k), {}).get("reason") == "no visible ink" for k in gained):
        raise ValueError("a covered word has a contradictory no-visible-ink judgment")
    owners = defaultdict(list)
    for frame, wid, rd, lid, i in sorted(links):
        owners[rd, lid, i].append((frame, wid))
    results = []
    for key, base in sorted(missing.items()):
        if key in gained:
            continue
        audit = decisions.get(("audit", key), {})
        decision = decisions.get(("cuts", key)) or decisions.get(("placement", key))
        if not decision:
            raise ValueError(f"{key}: gap missing a recovery decision")
        if decision["reason"] == "accepted":
            raise ValueError(f"{key}: accepted without saved glyphs")
        results.append(
            dict(
                config_hash=cfg.hash,
                **{c: base[c] for c in ("reader", "folio", "locus_id", "word_index")},
                reason=audit.get("reason") or decision["reason"],
                baseline_reason=base["reason"],
                word_ids=" ".join(wid for _, wid in owners[key]),
                physical_folios=" ".join(sorted({frame for frame, _ in owners[key]})),
                recovery_reason=decision["reason"],
                evidence=audit.get("evidence") or decision.get("evidence", ""),
                sheet=f"audit/{audit['sheet']}" if audit else decision.get("sheet", ""),
            )
        )
    gains = Counter(k[0] for k in gained)
    coverage = []
    for row in baseline["coverage"]:
        rd, n, before = row["reader"], row["transcribed"], row["covered"]
        after = before + gains[rd]
        coverage.append(
            dict(
                config_hash=cfg.hash,
                baseline_config_hash=source.hash,
                reader=rd,
                transcribed=n,
                before=before,
                after=after,
                gained=gains[rd],
                lost=0,
                missing=n - after,
                coverage_before=before / n,
                coverage_after=after / n,
            )
        )
    if sum(r["missing"] for r in coverage) != len(results):
        raise ValueError("comparison denominators do not reconcile")
    with TemporaryDirectory(dir=root) as tmp:
        tmp = Path(tmp)
        index, distinct_ink, distinct_new_ink = sheets_and_ownership(cfg, source, additions, words, tmp / "sheets")
        inherited = append_units(old / "units.parquet", tmp / "units.parquet", additions, recover_hash)
        dest = root / "comparison_l10"
        dest.mkdir(exist_ok=True)
        for filename, rows, fields in [
            ("coverage", coverage, list(coverage[0])),
            (
                "gained_words",
                gained_rows,
                [
                    "config_hash",
                    "reader",
                    "locus_id",
                    "word_index",
                    "physical_folio",
                    "word_id",
                    "units",
                    "expected_units",
                    "sequence",
                    "positions",
                    "hypothesis_source",
                ],
            ),
            (
                "missing_words",
                results,
                [
                    "config_hash",
                    "reader",
                    "folio",
                    "locus_id",
                    "word_index",
                    "reason",
                    "baseline_reason",
                    "word_ids",
                    "physical_folios",
                    "recovery_reason",
                    "evidence",
                    "sheet",
                ],
            ),
        ]:
            write_csv(tmp / f"{filename}.csv", rows, fields)
        report = dict(
            config_hash=cfg.hash,
            baseline_config_hash=source.hash,
            baseline_recover_config_hash=recover_hash,
            baseline=source["paths"]["processed"] + "/" + old.name,
            source_sha256=cfg["last_words"]["source_sha256"],
            added_unit_tables=[s + "/units.parquet" for s in STAGES],
            audit_review_hashes=sorted(
                {r["audit_review_hash"] for (stage, _), r in decisions.items() if stage == "audit"}
            ),
            combined_unit_table="units.parquet",
            inherited_units_checked=inherited,
            added_units=len(additions),
            gained_reader_words=len(gained),
            distinct_added_mask_pixels=distinct_ink,
            distinct_previously_unextracted_pixels=distinct_new_ink,
            foreign_pixels=sum(r["foreign_pixels"] for r in index),
            remaining_reader_words=len(results),
        )
        (tmp / "run.json").write_text(json.dumps(report, indent=2) + "\n")
        sheet_dir = root / "qa" / "new_cuts"
        sheet_dir.mkdir(parents=True, exist_ok=True)
        for stale in sheet_dir.glob("cuts-*.png"):
            if not (tmp / "sheets" / stale.name).exists():
                stale.unlink()
        for path in (tmp / "sheets").iterdir():
            path.replace(sheet_dir / path.name)
        for name in ("coverage.csv", "missing_words.csv", "gained_words.csv"):
            (tmp / name).replace(dest / name)
        (tmp / "units.parquet").replace(root / "units.parquet")
        (tmp / "run.json").replace(root / "run.json")
    return coverage
