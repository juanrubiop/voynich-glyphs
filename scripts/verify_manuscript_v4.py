"""Audit the composed manuscript against the three pinned source builds."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from scripts.audit_cut_quality import free_pixels, proxies, unit_coverage
from scripts.compare_last_words import identity, read_csv
from scripts.faint_verify import write_csv
from scripts.free_cut_sheets import composition_sheet
from scripts.prepare_manuscript_v4 import copy_checked
from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.glyphs.faint_build import read_run, write_json
from voynich_glyphs.labels.delta import _counts
from voynich_glyphs.recover.comparison import checked_pieces
from voynich_glyphs.recover.verify import union_counts
from voynich_glyphs.sources.http import sha256_file

LAYERS = ("l5", "l10", "l10_reviewed")
FRAME = ("region_x0", "region_y0", "region_w", "region_h")


def mask_pages(paths):
    """Read each mask column once, including snapshots with one manuscript-wide Parquet row group."""
    pages = defaultdict(list)
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(columns=["folio", *FRAME, "rle"]):
            groups = pc.run_end_encode(batch["folio"])
            start = 0
            for folio, end in zip(groups.values.to_pylist(), groups.run_ends.to_pylist(), strict=True):
                pages[folio].append(batch.slice(start, end - start))
                start = end
    return pages


def page_union(batches, shape):
    canvas = np.zeros(shape, dtype=bool)
    for batch in batches:
        # Slices can start inside a Parquet batch. Offsets index the original Arrow value buffer.
        encoded = batch["rle"]
        runs = encoded.values.to_numpy()
        offsets = encoded.offsets.to_numpy()
        frame = [batch[col].to_numpy() for col in FRAME]
        for (x, y, w, h), start, end in zip(zip(*frame, strict=True), offsets[:-1], offsets[1:], strict=True):
            counts = runs[start:end].tolist()
            canvas[y:y+h, x:x+w] |= rle.decode(counts, (h, w))
    return canvas


def pixel_audit(cfg, base, out, rc):
    """Check all saved hypotheses and every candidate in one physical S1 frame at a time."""
    pieces = checked_pieces(cfg, rc, out / "l10", out / "l10_reviewed")
    # Keep only mask columns resident. The heavy build lock covers this pass.
    masks = {}
    for layer in LAYERS:
        for tag, root in (("v3", base), ("v4", out)):
            paths = [root / layer / "units.parquet"]
            if layer != "l5":
                paths.append(root / layer / "free_units.parquet")
            masks[tag, layer] = mask_pages(paths)
    archive_path = "l10_reviewed/excluded_pieces.parquet"
    for tag, root in (("v3", base), ("v4", out)):
        masks[tag, "archive"] = mask_pages([root / archive_path])
    folios = sorted(set(cfg.pilot_folios).union(pieces, *masks.values()))
    totals = defaultdict(Counter)
    for folio in folios:
        frames = {key: by_page.pop(folio, []) for key, by_page in masks.items()}
        height = width = 0
        for batches in frames.values():
            for batch in batches:
                x, y, w, h = (batch[col].to_numpy() for col in FRAME)
                if (x < 0).any() or (y < 0).any():
                    raise ValueError(f"{folio}: negative S1 frame origin")
                height = max(height, (y + h).max())
                width = max(width, (x + w).max())
        for part in pieces.get(folio, ()):
            h, w = part.mask.shape
            height, width = max(height, part.y0 + h), max(width, part.x0 + w)
        shape = (height, width)
        current = {}
        for layer in (*LAYERS, "archive"):
            old = page_union(frames["v3", layer], shape)
            new = page_union(frames["v4", layer], shape)
            lost = int(np.count_nonzero(old & ~new))
            added = int(np.count_nonzero(new & ~old))
            if lost or (layer == "archive" and added):
                raise ValueError(f"{folio}/{layer}: {lost} v3 pixels lost, {added} pixels added")
            totals[layer].update(v3=int(old.sum()), v4=int(new.sum()), lost=lost, added=added)
            if layer != "l5":
                current[layer] = new
        l9 = np.zeros(shape, dtype=bool)
        for part in pieces.get(folio, ()):
            h, w = part.mask.shape
            l9[part.y0:part.y0+h, part.x0:part.x0+w] |= part.mask
        counts = union_counts(current["l10"], current["l10_reviewed"], current["archive"], l9)
        for field in ("lost", "ordinary_lost", "l9_missing", "archive_in_glyphs", "archive_outside_l9"):
            if counts[field]:
                raise ValueError(f"{folio}: reviewed v4 pixel check {field} = {counts[field]}")
        totals["review"].update(counts, l9=int(l9.sum()))
    return dict(folios=len(folios), **totals)


def identities(base, readers):
    cols = ["word_id", *[f"{rd.lower()}_locus_id" for rd in readers]]
    words = pq.read_table(base / "l2/words.parquet", columns=cols).to_pylist()
    return {(r["word_id"], rd): r[f"{rd.lower()}_locus_id"] for r in words for rd in readers}


def check_gains(old, new, additions):
    if old - new:
        raise ValueError(f"Lost {len(old - new)} previously covered reader identities")
    gained = new - old
    if gained != additions - old or not additions <= new:
        raise ValueError("Coverage gains differ from the accepted last-words identities")
    return dict(covered=Counter(rd for rd, _, _ in new), gained=Counter(rd for rd, _, _ in gained), lost=0)


def reviewed_gaps(current, side, cfg_hash, evidence_dir, comparison_dir):
    reviewed = [r for r in current if r["build"] == "l10_reviewed"]
    gaps = {identity(r): r for r in reviewed}
    adjudicated = {identity(r): r for r in side}
    if set(gaps) != set(adjudicated) or len(adjudicated) != len(side) or len(gaps) != len(reviewed):
        raise ValueError("Reviewed missing-word identities differ from the last-words adjudications")
    sheets = {}
    audit = (evidence_dir / "audit").resolve()
    for name in sorted({r["sheet"] for r in side if r["sheet"]}):
        source = (evidence_dir / name).resolve()
        if not source.is_relative_to(audit):
            raise ValueError(f"{name}: evidence sheet outside the source audit")
        dest = Path("evidence/audit") / source.relative_to(audit)
        copy_checked(source, comparison_dir / dest, sha256_file(source))
        sheets[name] = dest.as_posix()
    rows = []
    for key, decision in sorted(adjudicated.items()):
        source_sheet = decision["sheet"]
        rows.append(dict(decision, config_hash=cfg_hash, source_config_hash=decision["config_hash"],
                         pipeline_reason=gaps[key]["reason"],
                         sheet=sheets.get(source_sheet, "")))
    return rows


def write_index(qa, report):
    review = report["pixels"]["review"]
    paragraphs = [
        "# Manuscript v4 verification",
        f"Pipeline `{report['config_hash']}` covers {report['pixels']['folios']} physical frames. "
        f"All reader identities covered by v3 at each layer retain units. Reviewed L10 retains "
        f"{review['after']:,} distinct S1 glyph pixels, with {review['archive']:,} pixels in the drawing archive.",
        "The audit records per-layer gains, per-candidate pixel checks, agreement and closed-loop proxies, "
        "and free-unit label outcomes. [Machine-readable verification](v4-audit.json)",
        "The cut sheets place the saved hypotheses beside the manuscript ink. "
        "[Last-word additions](last/new_cuts/cuts-01.png) · "
        "[Reviewed ring refits](quality/ring-cuts-l10_reviewed.png) · "
        "[Free-unit segmentation](quality/free-cuts/before-after.png) · "
        "[New free split on the left f101v scan](f101v-free-split.png)",
    ]
    path = qa / "index.md"
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n\n".join(paragraphs) + "\n")
    temporary.replace(path)


def verify(cfg):
    config_paths = cfg["composition"]["sources"]
    sources = {key: Config.load(cfg.root / path, root=cfg.root) for key, path in config_paths.items()}
    base, last, quality = (sources[key].path_of("processed") for key in ("v3", "last", "quality"))
    out = cfg.path_of("processed")
    comparison = out / "comparison_l10"
    readers = cfg["glyphs"]["readers"]
    links = {root: identities(root, readers) for root in (base, out)}
    coverage = {(r["build"], r["reader"]): int(r["covered"]) for r in read_csv(comparison / "coverage.csv")}
    gained_rows = read_csv(last / "comparison_l10/gained_words.csv")
    additions = {identity(r) for r in gained_rows}
    gaps = reviewed_gaps(read_csv(comparison / "missing_words.csv"), read_csv(last / "comparison_l10/missing_words.csv"),
                         cfg.hash, last, comparison)
    quality_audit = sources["quality"].path_of("qa") / "cut-quality.json"
    quality_layers = json.loads(quality_audit.read_text())["layers"]
    report = dict(config_hash=cfg.hash, source_hashes={k: v.hash for k, v in sources.items()}, layers={},
                  gained_sequences=Counter(r["sequence"] for r in gained_rows),
                  unresolved_positions=sum(int(r["expected_units"]) - int(r["units"]) for r in gained_rows),
                  gap_reasons=Counter(r["reason"] for r in gaps))
    for layer in LAYERS:
        before, after = (unit_coverage(root / layer / "units.parquet", links[root], readers) for root in (base, out))
        result = check_gains(before, after, additions)
        if any(result["covered"][rd] != coverage[layer, rd] for rd in readers):
            raise ValueError(f"{layer}: saved coverage disagrees with unit identities")
        side = quality_layers[layer]["proxies"]
        result["proxies"] = dict(v3=side["before"], quality=side["after"],
                                 v4=proxies(out, layer, cfg["cut_quality"]["rings"]["folios"]))
        if layer != "l5":
            result["free_pixels"] = {
                name: free_pixels(root / layer / "free_units.parquet", out / layer / "free_units.parquet")
                for name, root in (("vs_v3", base), ("vs_quality", quality))
            }
            label_dir = "l11_reviewed" if layer == "l10_reviewed" else "l11"
            side_labels = read_run(quality / label_dir)
            votes = pq.read_table(out / label_dir / "suggestions.parquet", filters=[("origin", "=", "free")],
                                  columns=["suggested_sta", "verdict"]).to_pylist()
            result["label_outcomes"] = dict(v3=side_labels["before_counts"], quality=side_labels["after_counts"],
                                            v4=_counts(votes))
        report["layers"][layer] = result
    rc = Config.load(base / "interim/live/recover_reviewed.yaml", root=cfg.root)
    report["pixels"] = pixel_audit(cfg, base, out, rc)
    pinned_new_ink = read_run(last)["distinct_previously_unextracted_pixels"]
    if report["pixels"]["l10_reviewed"]["added"] != pinned_new_ink:
        raise ValueError("Reviewed pixel gains differ from the accepted last-words masks")
    if gaps:
        temporary = comparison / "reviewed_gap_reasons.tmp"
        write_csv(temporary, gaps, gaps[0].keys())
        temporary.replace(comparison / "reviewed_gap_reasons.csv")
    qa = cfg.path_of("qa")
    qa.mkdir(exist_ok=True, parents=True)
    composition_sheet(cfg)
    write_json(qa / "v4-audit.json", report)
    write_index(qa, report)
    print(f"Verified {report['pixels']['folios']} physical frames. See {qa / 'v4-audit.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    verify(Config.load(parser.parse_args().config))
