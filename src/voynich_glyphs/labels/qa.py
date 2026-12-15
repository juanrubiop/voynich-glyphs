"""L11 QA from the votes and the S1 crops that were shown to the model."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from itertools import batched, zip_longest
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

Crop = Callable[[dict], Image.Image]


def _pct(n: int, total: int) -> str:
    return f"{100 * n / total:.1f}%" if total else "—"


def calibration(plants: list[dict]) -> dict[str, Counter]:
    """Count all held-out units per transcription label, including missed and inconclusive votes."""
    counts = defaultdict(Counter)
    for row in plants:
        c = counts[row["expected_sta"]]
        c["planted"] += 1
        c["match"] += row["suggested_sta"] == row["expected_sta"]
        c["suggestion"] += row["suggested_sta"] is not None
        c["no_answer"] += row["n_valid"] == 0
    return dict(counts)


def _class_examples(rows: list[dict], count: int) -> list[dict]:
    """Rotate through folios in each class, using stable IDs to select within a folio."""
    classes = defaultdict(lambda: defaultdict(list))
    for row in sorted(rows, key=lambda r: (r["folio"], r["unit_id"])):
        classes[row["verdict"]][row["folio"]].append(row)
    result = []
    for _, groups in sorted(classes.items()):
        selected = (row for group in zip_longest(*groups.values()) for row in group if row)
        result.extend(row for _, row in zip(range(count), selected))
    return result


def _sheets(
    qdir: Path, stem: str, rows: list[dict], crop: Crop, q: dict,
    caption: Callable[[dict], tuple[str, str]],
) -> list[str]:
    """Paginate the selected rows, retaining each crop's aspect ratio."""
    names = []
    cols = q["sheet_columns"]
    cw, ch = q["cell_width_px"], q["cell_height_px"]
    cap_h, font_px = q["caption_height_px"], q["font_size_px"]
    font = ImageFont.load_default(size=font_px)
    for page, chunk in enumerate(batched(rows, cols * q["sheet_rows"]), start=1):
        height = ((len(chunk) + cols - 1) // cols) * ch
        sheet = Image.new("RGB", (min(cols, len(chunk)) * cw, height), "white")
        draw = ImageDraw.Draw(sheet)
        for i, row in enumerate(chunk):
            x, y = (i % cols) * cw, (i // cols) * ch
            tile = ImageOps.contain(crop(row), (cw, ch - cap_h), Image.Resampling.LANCZOS)
            sheet.paste(tile, (x + (cw - tile.width) // 2, y + (ch - cap_h - tile.height) // 2))
            for line, label in enumerate(caption(row)):
                draw.text((x + cw // 2, y + ch - cap_h + line * cap_h // 2), label,
                          fill="black", font=font, anchor="mt")
        name = f"{stem}-{page:03d}.jpg"
        sheet.save(qdir / name, quality=q["jpeg_quality"])
        names.append(name)
    # A rebuild can have fewer rejects or classes than its predecessor.
    for path in qdir.glob(f"{stem}-*.jpg"):
        if path.name not in names and path.stem.removeprefix(stem + "-").isdigit():
            path.unlink()
    return names


def _links(names: Iterable[str]) -> str:
    return " · ".join(f"[{name}]({name})" for name in names) or "No examples."


def _majority(row: dict, repeats: int) -> str:
    support = row["votes"].count(row["verdict"])
    if support:
        return f"{support}/{repeats}"
    return f"{row['n_valid']}/{repeats} votes"


def write_report(
    out_dir: Path, lc: dict, config_hash: str, labels_hash: str, free_rows: list[dict],
    plant_rows: list[dict], attach_rows: list[dict], unit_crop: Crop, attachment_crop: Crop,
    classes: dict[str, str | None], *, new_free_rows: list[dict] | None = None,
) -> Path:
    qdir = out_dir / "qa"
    qdir.mkdir(parents=True, exist_ok=True)
    q = lc["qa"]
    repeats = lc["model"]["repeats"]
    suggestion_counts = Counter(r["verdict"] for r in free_rows)
    proposed = sum(r["suggested_sta"] is not None for r in free_rows)
    title = "L11 label suggestions and attachment review" if new_free_rows is None else "L11 reviewed free-unit labels"
    out = [f"# {title}", "",
           f"Pipeline config `{config_hash}`, labels config `{labels_hash}`. "
           f"The model was `{lc['model']['name']}`, with {repeats} votes requested per query.", "",
           "S1 images from Beinecke Rare Book & Manuscript Library, Yale University, MS 408. "
           "Each crop caption gives the source folio.", "",
           "## Free units", "",
           f"Of {len(free_rows)} L10 free units, {proposed} ({_pct(proposed, len(free_rows))}) "
           f"received a suggested STA member. The reference sheet contained {len(classes)} classes. "
           "[Labelled reference exemplars](reference.png)", "",
           "| Model suggestion or outcome | EVA | Free units |",
           "|---|---|---:|"]
    for verdict, n in sorted(suggestion_counts.items()):
        out.append(f"| {verdict} | {classes.get(verdict) or '—'} | {n} |")

    def unit_caption(r):
        sta = r["suggested_sta"]
        title = f"{sta} ({classes[sta] or '—'})" if sta else r["verdict"].replace("_", " ")
        return f"{title} · {_majority(r, repeats)}", f"{r['folio']} · {r['unit_id']}"

    names = _sheets(qdir, "free", _class_examples(free_rows, q["examples_per_class"]), unit_crop, q, unit_caption)
    out += ["", f"The sheets show up to {q['examples_per_class']} units per verdict, rotating through folios. "
                "Captions identify the outlined unit, its suggested STA and EVA (when assigned), "
                "and the number of supporting votes out of the repeats requested.", "", _links(names), ""]
    if new_free_rows is not None:
        counts_new = Counter(r["verdict"] for r in new_free_rows)
        n_new = len(new_free_rows)
        n_sta = sum(r["suggested_sta"] is not None for r in new_free_rows)
        out += ["## Free units added by review", "",
                f"The model suggested a STA member for {n_sta}/{n_new} ({_pct(n_sta, n_new)}) new units. "
                f"The other {n_new - n_sta} have no suggested member.", "",
                "| STA member or vote outcome | EVA | Units | Share of new units |", "|---|---|---:|---:|"]
        for verdict, n in sorted(counts_new.items(), key=lambda item: (-item[1], item[0])):
            out.append(f"| {verdict} | {classes.get(verdict) or '—'} | {n} | {_pct(n, n_new)} |")
        sample = _class_examples(new_free_rows, q["examples_per_class"])
        names = _sheets(qdir, "new-free", sample, unit_crop, q, unit_caption)
        out += ["", "These sheets sample the new units by verdict.", "", _links(names), ""]
    out += ["## Calibration against the transcription", ""]
    counts = calibration(plant_rows)
    overall = sum(counts.values(), Counter())
    if overall["planted"] > overall["no_answer"]:
        out.append(f"The model suggested the exact transcription STA member for {overall['match']}/{len(plant_rows)} "
                   f"held-out L5 units ({_pct(overall['match'], len(plant_rows))}). "
                   "The denominator includes abstentions, split votes and unanswered queries.")
    else:
        out.append(f"The agreement proxy is unavailable. No valid votes were recorded for the "
                   f"{len(plant_rows)} held-out L5 units.")
    out += ["This proxy measures agreement with the three readers on selected labelled units. "
            "Each reference class with no available plant has a zero count.", "",
            "| Transcription STA | EVA | Planted | Exact match | Exact match / planted | Any STA suggestion "
            "| No valid vote |", "|---|---|---:|---:|---:|---:|---:|"]
    for sta in sorted(classes.keys() | counts.keys()):
        c = counts.get(sta, Counter())
        out.append(f"| {sta} | {classes.get(sta) or '—'} | {c['planted']} | {c['match']} | "
                   f"{_pct(c['match'], c['planted']) if c['planted'] > c['no_answer'] else '—'} | "
                   f"{c['suggestion']} | {c['no_answer']} |")

    path = qdir / "report.md"
    if new_free_rows is not None and not attach_rows:
        path.write_text("\n".join(out) + "\n", encoding="utf-8")
        return path

    def att_caption(r):
        label = r["verdict"].replace("_", " ")
        return (f"{r['folio']} · {label} · {_majority(r, repeats)}",
                f"{r['cand_id'][:8]} / {r['word_id'][:8]}")

    counts_att = Counter((r["decision"], r["verdict"]) for r in attach_rows)
    decisions = Counter(r["decision"] for r in attach_rows)
    pieces = {(r["folio"], r["cand_id"]) for r in attach_rows}
    rejects = sorted((r for r in attach_rows if r["decision"] == "reject"),
                     key=lambda r: (r["verdict"], r["folio"], r["cand_id"], r["word_id"]))
    reject_pieces = Counter((r["folio"], r["cand_id"]) for r in rejects)
    all_pieces = Counter((r["folio"], r["cand_id"]) for r in attach_rows)
    full_reject = sum(n == all_pieces[key] for key, n in reject_pieces.items())
    out += ["", "## Attachment review", "",
            f"{len(attach_rows)} candidate–word pairs came from {len(pieces)} attached or split L10 pieces. "
            f"The model voted to keep {decisions['keep']} pairs and reject {decisions['reject']}. "
            f"{decisions['review']} pairs require review. "
            "Votes for drawing, folio number and other all count toward rejection. The reason is "
            "reported as no_majority when those votes differ without a majority for one reason. "
            f"Every recipient was rejected for {full_reject} pieces. "
            f"Only some recipients were rejected for {len(reject_pieces) - full_reject} pieces.", "",
            "| Decision | Model vote outcome | Candidate–word pairs |",
            "|---|---|---:|"]
    for (decision, verdict), n in sorted(counts_att.items()):
        out.append(f"| {decision} | {verdict} | {n} |")
    names = _sheets(qdir, "rejected", rejects, attachment_crop, q, att_caption)
    out += ["", "The rejected sheets show every rejected candidate–word pair with the submitted ink tinted. "
            "The second caption line gives the first eight characters of the candidate and word IDs.", "",
            _links(names), "", "### Previously reported hatching and folio numbers", "",
            "These folios were selected from the L10 review. The sheets include all decisions for their "
            "attachments so that a retained mark can also be inspected.", "",
            "| Folio | Pairs | Keep | Reject | Review | Drawing | Folio number | Other |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    watch = []
    for folio in q["watch_folios"]:
        page = sorted((r for r in attach_rows if r["folio"] == folio),
                      key=lambda r: (r["cand_id"], r["word_id"]))
        page_decisions = Counter(r["decision"] for r in page)
        outcomes = Counter(r["verdict"] for r in page)
        out.append(f"| {folio} | {len(page)} | {page_decisions['keep']} | {page_decisions['reject']} | "
                   f"{page_decisions['review']} | {outcomes['drawing']} | {outcomes['folio_number']} | "
                   f"{outcomes['other']} |")
        watch.extend(page)
    names = _sheets(qdir, "watch", watch, attachment_crop, q, att_caption)
    out += ["", _links(names), ""]
    path.write_text("\n".join(out), encoding="utf-8")
    return path
