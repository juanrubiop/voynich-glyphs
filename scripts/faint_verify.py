"""Verify the faint side build against the saved v2 L5 and recovered L10.

Run with python -m scripts.faint_verify --config configs/manuscript_v2_faint.yaml.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

from scripts.compare_manuscript import summarize
from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.images import load_s1
from voynich_glyphs.recover.qa import _paste
from voynich_glyphs.recover.run import recover_hash


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def keys(path, kind):
    if kind == "units":
        return pq.read_table(path, columns=["unit_id"])["unit_id"].combine_chunks()
    data = pq.read_table(path, columns=["word_id", "method"])
    return pc.binary_join_element_wise(data["word_id"], data["method"], "/").combine_chunks()


def check_records(before, after, kind):
    """Compare every field of each pre-existing positive row by ID, in bounded batches.

    Parquet can store an entire manuscript layer in one row group. A temporary Arrow
    file indexes small result batches for exact comparisons even when row order differs.
    """
    filename = f"{kind}.parquet"
    before, after = before / filename, after / filename
    old_ids, new_ids = keys(before, kind), keys(after, kind)
    for ids, path in [(old_ids, before), (new_ids, after)]:
        if ids.null_count or pc.count_distinct(ids).as_py() != len(ids):
            raise ValueError(f"{path}: duplicate or missing {kind} ID")
    retained = pc.index_in(old_ids, value_set=new_ids)
    if retained.null_count:
        raise ValueError(f"{after}: {retained.null_count} old {kind} IDs disappeared")
    added = new_ids.filter(pc.invert(pc.is_in(new_ids, value_set=old_ids))).to_pylist()
    columns = [c for c in pq.read_schema(before).names if c != "config_hash"]
    if not set(columns) <= set(pq.read_schema(after).names):
        raise ValueError(f"{after}: lost baseline columns")
    compared = offset = 0
    batch_size = 2048
    starts = [0]
    with tempfile.TemporaryFile(dir=after.parent) as spool:
        new = pq.ParquetFile(after)
        schema = pa.schema([new.schema_arrow.field(c) for c in columns])
        with pa.ipc.new_file(spool, schema) as writer:
            for batch in new.iter_batches(batch_size=batch_size, columns=columns, use_threads=False):
                writer.write_batch(batch)
                starts.append(starts[-1] + len(batch))
        reader = pa.ipc.open_file(spool)
        starts = np.asarray(starts)
        for old in pq.ParquetFile(before).iter_batches(batch_size=batch_size, columns=columns, use_threads=False):
            index = retained.slice(offset, len(old))
            offset += len(old)
            if kind == "words":
                positive = pc.greater(old["n_units"], 0)
                old, index = old.filter(positive), index.filter(positive)
            index = index.to_numpy()
            block_ids = starts.searchsorted(index, side="right") - 1
            for block_id in np.unique(block_ids):
                positions = np.flatnonzero(block_ids == block_id)
                expected = old.take(positions)
                actual = reader.get_batch(block_id).take(index[positions] - starts[block_id])
                for name in columns:
                    if not expected[name].equals(actual[name]):
                        raise ValueError(f"{after}: baseline {kind} changed in column {name}")
            compared += len(index)
    return compared, added


def missing_lookup(rows):
    return {(r["reader"], r["locus_id"], r["word_index"]): r for r in rows}


def compare_layers(cfg, source, out):
    pinned = cfg["faint"]["source_hash"]
    side_hash = cfg.hash
    recovery_hash = recover_hash(Config.load(cfg.root / cfg["faint"]["recover_config"]).data)
    coverage, missing, remaining = [], [], {}
    for layer in ("l5", "l10"):
        for build, config, result_hash in [("v2", source, pinned), ("faint", cfg, side_hash)]:
            directory = config.path_of("processed") / "l10" if layer == "l10" else None
            summary = summarize(config, input_hash=pinned, result_hash=result_hash, recover_dir=directory,
                                recover_hash=recovery_hash if directory is not None else None)
            metadata = dict(build=build, layer=layer, config_hash=result_hash)
            coverage.extend(dict(**metadata, **r) for r in summary["coverage"])
            missing.extend(dict(**metadata, **r) for r in summary["missing_words"])
            remaining[build, layer] = missing_lookup(summary["missing_words"])
    write_csv(out / "coverage.csv", coverage, list(coverage[0]))
    write_csv(out / "missing_words.csv", missing, ["build", "layer", "config_hash", "reader", "folio",
                                                 "locus_id", "word_index", "reason"])
    changes = []
    transitions = [
        (("v2", "l5"), ("v2", "l10")), (("v2", "l5"), ("faint", "l5")),
        (("v2", "l10"), ("faint", "l10")),
    ]
    for before, after in transitions:
        a, b = remaining[before], remaining[after]
        gained, lost = a.keys() - b.keys(), b.keys() - a.keys()
        if after[0] == "faint" and lost:
            raise ValueError(f"{after}: {len(lost)} previously covered reader words lost")
        for keys_, rows, change in [(gained, a, "gained"), (lost, b, "lost")]:
            for key in sorted(keys_):
                changes.append(dict(before="_".join(before), after="_".join(after), source_hash=pinned,
                                    config_hash=side_hash if after[0] == "faint" else pinned, change=change, **rows[key]))
    write_csv(out / "changes.csv", changes, ["before", "after", "source_hash", "config_hash", "change", "reader",
                                             "folio", "locus_id", "word_index", "reason"])
    return remaining


def group_units(added, readers):
    groups = defaultdict(list)
    for row in added:
        if row["method"] not in readers:
            raise ValueError(f"unexpected baseline method {row['method']} on a new unit")
        groups[row["word_id"], row["method"]].append(row)
    for key in groups:
        groups[key].sort(key=lambda row: row["position"])
    return groups


def read_additions(source, side, readers):
    """Verify existing rows and collect new reader units by box and method."""
    units, words = check_records(source, side, "units"), check_records(source, side, "words")
    path = side / "units.parquet"
    added = []
    if units[1]:
        ids = pa.array(units[1])
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, use_threads=False):
            added.extend(batch.filter(pc.is_in(batch["unit_id"], value_set=ids)).to_pylist())
    groups = group_units(added, readers)
    touched = sorted({wid for wid, _ in groups})
    prior = pq.read_table(source / "words.parquet", columns=["word_id", "method", "n_units"],
                          filters=[("word_id", "in", touched)]).to_pylist() if touched else []
    previously_segmented = {r["word_id"] for r in prior if r["n_units"] and r["method"] in readers}
    return dict(preserved_units=units[0], preserved_positive_alignments=words[0], added_units=len(added),
                added_word_rows=len(words[1]), rescued_boxes_with_an_existing_reader=len(previously_segmented)), groups


def attach_words(cfg, groups, eligible):
    wanted = {wid for wid, _ in groups}
    cols = ["word_id", "folio", "illustration", "x", "y", "w", "h", "box_x", "box_y", "box_w", "box_h"]
    cols += [r.lower() + "_locus_id" for r in cfg["glyphs"]["readers"]]
    words = {row["word_id"]: row for row in pq.read_table(
        cfg.path_of("words") / "words.parquet", columns=cols, filters=[("word_id", "in", sorted(wanted))]
    ).to_pylist()} if wanted else {}
    new_tokens = set()
    for (wid, method), rows in groups.items():
        locus = words[wid][method.lower() + "_locus_id"]
        for row in rows:
            key = method, locus, row["reader_word_index"]
            if key not in eligible:
                raise ValueError(f"{wid}: new unit attached to a word outside the gap inventory: {key}")
            new_tokens.add(key)
    return words, new_tokens


def sample_words(cfg, groups, words, *, all_boxes=False):
    """Sample distinct boxes round-robin across illustration sections."""
    readers = list(cfg["glyphs"]["readers"])
    first = cfg["glyphs"]["qa"]["sheet_method"]
    priority = [first] + [r for r in readers if r != first]
    sections = defaultdict(list)
    for wid, word in sorted(words.items()):
        reader = next(rd for rd in priority if (wid, rd) in groups)
        sections[word["illustration"] or "unclassified"].append((wid, reader))
    rng = random.Random(cfg["project"]["random_seed"])
    for entries in sections.values():
        rng.shuffle(entries)
    sample = []
    count = len(words) if all_boxes else cfg["faint"]["qa"]["sample_words"]
    while any(sections.values()) and len(sample) < count:
        for section in sorted(sections):
            if sections[section] and len(sample) < count:
                sample.append(sections[section].pop())
    return sample


def automatic_order(cfg, groups, words, anchor_pairs):
    """Keep the original reader and gallery position when a later retry adds an alternative."""
    earlier = {key: rows for key, rows in groups.items() if key not in anchor_pairs}
    earlier_boxes = {wid for wid, _ in earlier}
    first = {wid: word for wid, word in words.items() if wid in earlier_boxes}
    anchors = {wid: word for wid, word in words.items() if wid not in earlier_boxes}
    return (sample_words(cfg, earlier, first, all_boxes=True)
            + sample_words(cfg, groups, anchors, all_boxes=True))


def other_word_masks(units, baseline):
    """Union actual ink in the new box-reader frame and intersect other original words."""
    x0, y0 = (int(min(u[c] for u in units)) for c in ("x_min", "y_min"))
    x1, y1 = (int(max(u[c] for u in units)) for c in ("x_max", "y_max"))
    first = units[0]
    keep = pc.and_(pc.equal(baseline["method"], first["method"]),
                   pc.not_equal(baseline["word_id"], first["word_id"]))
    for column, boundary, predicate in [
        ("x_min", x1, pc.less), ("x_max", x0, pc.greater),
        ("y_min", y1, pc.less), ("y_max", y0, pc.greater),
    ]:
        keep = pc.and_(keep, predicate(baseline[column], boundary))
    shape = (y1 - y0, x1 - x0)

    def union(rows):
        area = np.zeros(shape, np.uint8)
        for u in rows:
            mask = rle.decode(u["rle"], (u["region_h"], u["region_w"]))
            area |= _paste(shape, mask, u["region_x0"] - x0, u["region_y0"] - y0)
        return area

    added = union(units)
    shared = added & union(baseline.filter(keep).to_pylist())
    return x0, y0, added, shared


def overlap_report(cfg, path, groups, words, out):
    side_hash = cfg.hash
    pages = defaultdict(list)
    for wid, reader in groups:
        pages[words[wid]["folio"]].append((wid, reader))
    rows, masks = [], {}
    cols = ["word_id", "method", "rle", "x_min", "x_max", "y_min", "y_max",
            "region_x0", "region_y0", "region_h", "region_w"]
    for folio, pairs in sorted(pages.items()):
        page = pq.read_table(path, columns=cols, filters=[("folio", "=", folio)])
        for wid, reader in sorted(pairs):
            x0, y0, added, intersection = other_word_masks(groups[wid, reader], page)
            area, shared = int(added.sum()), int(intersection.sum())
            if shared:
                masks[wid, reader] = x0, y0, Image.fromarray(intersection.astype(bool))
            rows.append(dict(config_hash=side_hash, folio=folio, word_id=wid, reader=reader,
                             locus=words[wid][reader.lower() + "_locus_id"], pixels=area,
                             pixels_in_other_v2_words=shared, fraction=shared / area))
    write_csv(out / "other_word_overlap.csv", rows,
              ["config_hash", "folio", "word_id", "reader", "locus", "pixels", "pixels_in_other_v2_words", "fraction"])
    result = {}
    for method in ["all"] + sorted({r["reader"] for r in rows}):
        selected = [r for r in rows if method == "all" or r["reader"] == method]
        area = sum(r["pixels"] for r in selected)
        shared = sum(r["pixels_in_other_v2_words"] for r in selected)
        result[method] = dict(box_readers=len(selected), any_overlap=sum(r["fraction"] > 0 for r in selected),
                              majority_overlap=sum(r["fraction"] > 0.5 for r in selected),
                              entire_overlap=sum(r["fraction"] == 1 for r in selected),
                              pixels=area, pixels_in_other_v2_words=shared, fraction=shared / area if area else None)
    examples = {}
    for r in sorted(rows, key=lambda a: (-a["fraction"], -a["pixels_in_other_v2_words"])):
        if r["pixels_in_other_v2_words"]:
            examples.setdefault(r["word_id"], r["reader"])
    return result, list(examples.items()), masks


# Fixed contrasting colours identify adjacent STA positions in a visual aid.
PALETTE = ("#008d5e", "#c4285b", "#147dce", "#c97900", "#7448ce", "#009aaa")


def unit_row(rgb, word, units, pad, tile, overlap=None):
    x, y, w, h = [word[k] for k in ("x", "y", "w", "h")]
    bx, by, bw, bh = [word[k] for k in ("box_x", "box_y", "box_w", "box_h")]
    x0 = max(0, int(np.floor(min(x, bx, *(u["x_min"] for u in units)))) - pad)
    y0 = max(0, int(np.floor(min(y, by, *(u["y_min"] for u in units)))) - pad)
    x1 = min(rgb.shape[1], int(np.ceil(max(x + w, bx + bw, *(u["x_max"] for u in units)))) + pad + 1)
    y1 = min(rgb.shape[0], int(np.ceil(max(y + h, by + bh, *(u["y_max"] for u in units)))) + pad + 1)
    raw = Image.fromarray(rgb[y0:y1, x0:x1])
    tinted = raw.copy()
    isolated = Image.new("RGB", raw.size, "white")
    for pos, u in enumerate(units):
        mask = Image.fromarray(rle.decode(u["rle"], (u["region_h"], u["region_w"])))
        at = (u["region_x0"] - x0, u["region_y0"] - y0)
        colour = PALETTE[pos % len(PALETTE)]
        tinted.paste(colour, at, mask)
        isolated.paste(colour, at, mask)
    tinted = Image.blend(raw, tinted, 0.65)
    if overlap is not None:
        # Leave other assigned ink in gray so the shared pixels stand out.
        isolated = isolated.convert("L").convert("RGB")
        xx, yy, mask = overlap
        isolated.paste("#e42708", (xx - x0, yy - y0), mask)
    ImageDraw.Draw(raw).rectangle((bx - x0, by - y0, bx + bw - x0, by + bh - y0), outline="#d13919", width=1)
    ImageDraw.Draw(raw).rectangle((x - x0, y - y0, x + w - x0, y + h - y0), outline="#007b9a", width=1)
    scale = min(5 * tile / raw.width, 2 * tile / raw.height)
    size = (max(1, round(raw.width * scale)), max(1, round(raw.height * scale)))
    return [panel.resize(size, Image.Resampling.LANCZOS) for panel in [raw, tinted, isolated]]


def sheets(cfg, out, groups, words, sampled=None, overlaps=None):
    out.mkdir(parents=True, exist_ok=True)
    side_hash = cfg.hash
    if sampled is None:
        sampled = sample_words(cfg, groups, words)
    qa = cfg["glyphs"]["qa"]
    rows, index = {}, []
    # Load each pinned scan once. Retain only the small rendered crops between pages.
    for folio in sorted({words[wid]["folio"] for wid, _ in sampled}):
        rgb = load_s1(cfg, folio)
        for wid, reader in sampled:
            word = words[wid]
            if word["folio"] == folio:
                rows[wid] = unit_row(rgb, word, groups[wid, reader], cfg["faint"]["qa"]["context_pad_px"],
                                     qa["tile_px"], None if overlaps is None else overlaps[wid, reader])
    per_sheet = cfg["faint"]["qa"]["words_per_sheet"]
    tile = qa["tile_px"]
    for start in range(0, len(sampled), per_sheet):
        entries = sampled[start:start + per_sheet]
        filename = f"rescued-{start // per_sheet + 1:02d}.png"
        pad = qa["crop_pad_px"]
        row_offset = tile // 2
        image = Image.new("RGB", ((5 * tile + pad) * 3, sum(row_offset + rows[wid][0].height + pad
                                                            for wid, _ in entries) + row_offset), "white")
        draw = ImageDraw.Draw(image)
        ink_label = "Also in another v2 same-reader box (red)" if overlaps is not None else "Assigned pixels by unit"
        for i, label in enumerate(["S1: registered (red), snapped (blue)", "Recovered unit masks on S1", ink_label]):
            draw.text(((5 * tile + pad) * i + pad, pad), label, fill="black")
        top = row_offset
        for number, (wid, reader) in enumerate(entries, start + 1):
            word = words[wid]
            labels = " ".join(u["label"] for u in groups[wid, reader])
            caption = f"{number}. {word[reader.lower() + '_locus_id']}  {reader}   "
            draw.text((pad, top + pad), caption, fill="black")
            left = pad + draw.textlength(caption)
            for pos, unit in enumerate(groups[wid, reader]):
                label = unit["label"] + "  "
                draw.text((left, top + pad), label, fill=PALETTE[pos % len(PALETTE)])
                left += draw.textlength(label)
            for i, panel in enumerate(rows[wid]):
                image.paste(panel, ((5 * tile + pad) * i + pad, top + row_offset))
            top += row_offset + rows[wid][0].height + pad
            index.append(dict(config_hash=side_hash, item=number, sheet=filename, folio=word["folio"],
                              section=word["illustration"], word_id=wid, reader=reader,
                              locus=word[reader.lower() + "_locus_id"], units=labels))
        image.save(out / filename)
    current_files = {r["sheet"] for r in index}
    for previous in out.glob("rescued-*.png"):
        if previous.name not in current_files:
            previous.unlink()
    write_csv(out / "index.csv", index, ["config_hash", "item", "sheet", "folio", "section",
                                         "word_id", "reader", "locus", "units"])


def verify(cfg, *, all_sheets=False):
    source = Config.load(cfg.root / cfg["faint"]["source_config"], root=cfg.root)
    out = cfg.path_of("processed") / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    remaining = compare_layers(cfg, source, out)
    # Scope is the intersection of the original boxed L5 gap inventory with recovered L10 misses.
    original = remaining["v2", "l5"]
    reasons = set(cfg["faint"]["missing_reasons"])
    eligible = {k for k, r in original.items() if set(r["reason"].split(" / ")) <= reasons}
    eligible &= remaining["v2", "l10"].keys()
    report = {}
    for layer in ("l5", "l10"):
        def layer_path(config):
            return config.path_of("glyphs") if layer == "l5" else config.path_of("processed") / "l10"

        result, groups = read_additions(layer_path(source), layer_path(cfg), cfg["glyphs"]["readers"])
        words, tokens = attach_words(cfg, groups, eligible)
        if tokens != remaining["v2", layer].keys() - remaining["faint", layer].keys():
            raise ValueError(f"{layer}: new unit identities differ from coverage gains")
        report[layer] = dict(**result, added_boxes=len(words), reader_words_gained=dict(Counter(k[0] for k in tokens)),
                             original_targets=len(eligible), still_missing=len(eligible - tokens))
        if layer == "l10":
            overlap, examples, masks = overlap_report(cfg, layer_path(source) / "units.parquet", groups, words, out)
            report[layer]["overlap_with_other_v2_reader_words"] = overlap
            directory = cfg.path_of("processed") / "qa" / "rescued"
            sheets(cfg, directory, groups, words)
            if all_sheets:
                complete = sample_words(cfg, groups, words, all_boxes=True)
                sheets(cfg, directory.parent / "rescued-all", groups, words, complete)
            sheets(cfg, directory / "highest-overlap", groups, words,
                   examples[:cfg["faint"]["qa"]["words_per_sheet"]], masks)
            candidates = cfg.path_of("processed") / "automatic" / "units.parquet"
            if candidates.exists():
                automatic = group_units(pq.read_table(candidates).to_pylist(), cfg["glyphs"]["readers"])
                candidate_words, _ = attach_words(cfg, automatic, eligible)
                word_path = candidates.with_name("words.parquet")
                anchor_pairs = set()
                if word_path.exists():
                    anchors = pq.read_table(word_path, columns=["word_id", "method"],
                                            filters=[("status", "=", "aligned_faint_line_initial_anchor"),
                                                     ("n_units", ">", 0)])
                    anchor_pairs = {(r["word_id"], r["method"]) for r in anchors.to_pylist()}
                complete = automatic_order(cfg, automatic, candidate_words, anchor_pairs)
                sheets(cfg, directory.parent / "automatic" / "gallery", automatic, candidate_words, complete)
    report["source_hash"] = cfg["faint"]["source_hash"]
    report["side_hash"] = cfg.hash
    (out / "preservation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--all-sheets", action="store_true", help="also render every rescued box, one reader per box")
    args = parser.parse_args()
    print(json.dumps(verify(Config.load(args.config), all_sheets=args.all_sheets), indent=2))
