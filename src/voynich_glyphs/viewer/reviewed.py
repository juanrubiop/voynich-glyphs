"""Export reviewed L10 glyph masks and L11 suggestions one folio at a time for offline inspection."""

import json
import logging
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import pyarrow.parquet as pq

from voynich_glyphs import rle
from voynich_glyphs.config import Config, hash_config
from voynich_glyphs.images import load_s1
from voynich_glyphs.recover.pixels import overlap_views
from voynich_glyphs.sources.http import sha256_file
from voynich_glyphs.viewer.demo import family_colours, sta_to_eva

log = logging.getLogger(__name__)
MASK_COLUMNS = ["unit_id", "method", "region_x0", "region_y0", "region_w", "region_h", "rle",
                "x_min", "y_min", "x_max", "y_max"]
WORD_COLUMNS = ["word_id", "line_id", "it_word", "rf_words", "gc_words", "zl_words"]


def choose_word_units(units, preference):
    """One reader (or component fallback) per word, plus retained residual ink."""
    by_word = defaultdict(lambda: defaultdict(list))
    for unit in units:
        if unit["x_min"] is not None:
            by_word[unit["word_id"]][unit["method"]].append(unit)
    for methods in by_word.values():
        for method in preference:
            if method in methods:
                yield from methods[method]
                break
        yield from methods.get("retained_word_ink", [])


def pack_mask(unit):
    """Crop the COCO RLE to the unit's own S1 bounds, preserving its exact pixels."""
    x0, y0, x1, y1 = [int(unit[k]) for k in ("x_min", "y_min", "x_max", "y_max")]
    w, h = x1 - x0, y1 - y0
    x, y = x0 - unit["region_x0"], y0 - unit["region_y0"]
    counts = unit["rle"]
    if (x, y, w, h) != (0, 0, unit["region_w"], unit["region_h"]):
        mask = rle.decode(counts, (unit["region_h"], unit["region_w"]))
        counts = rle.encode(mask[y:y + h, x:x + w])
    return {"id": unit["unit_id"], "method": unit["method"], "box": [x0, y0, w, h], "runs": counts}


def attachment_masks(l10, folio, free, words):
    """The reviewed route includes its residual free pixels. Subtract those exact saved masks."""
    by_candidate = defaultdict(list)
    for u in free:
        if u["method"] != "folio_number":
            by_candidate[u["cand_id"]].append(u)
    cols = ["cand_id", "recipient", "part_hash", "reader_px", "free_px",
            "region_x0", "region_y0", "region_w", "region_h", "rle"]
    rows = pq.read_table(l10 / "attachment_routes.parquet", columns=cols,
                         filters=[("folio", "=", folio), ("reader_px", ">", 0)]).to_pylist()
    attached = []
    for row in rows:
        x, y = row["region_x0"], row["region_y0"]
        w, h = row["region_w"], row["region_h"]
        counts = row["rle"]
        if row["free_px"]:
            mask = rle.decode(counts, (h, w))
            for u in by_candidate[row["cand_id"]]:
                residual = rle.decode(u["rle"], (u["region_h"], u["region_w"]))
                common = overlap_views(x, y, mask, u["region_x0"], u["region_y0"], residual)
                if common is not None:
                    own, removed = common
                    own &= ~removed
            counts = rle.encode(mask)
        if rle.area(counts) != row["reader_px"]:
            raise ValueError(f"{folio}: saved free masks disagree with attachment {row['part_hash']}")
        recipient = words[row["recipient"]]
        attached.append(dict(id=row["part_hash"], kind="attached", box=[x, y, w, h], runs=counts,
                             pixels=row["reader_px"], word=recipient["it_word"], line=recipient["line_id"]))
    return attached


def page_units(cfg, settings, folio, l10, l11, eva):
    filters = [("folio", "=", folio)]
    preference = settings["reader_preference"]
    cols = MASK_COLUMNS + ["word_id", "label", "family", "recovered_px"]
    word_rows = pq.read_table(l10 / "units.parquet", columns=cols,
                              filters=filters + [("method", "in", [*preference, "retained_word_ink"])]).to_pylist()
    words = {w["word_id"]: w for w in pq.read_table(cfg.path_of("words") / "words.parquet",
                                                     columns=WORD_COLUMNS, filters=filters).to_pylist()}
    rows = []
    for u in choose_word_units(word_rows, preference):
        word = words[u["word_id"]]
        reading = " ".join(word.get(f"{u['method'].lower()}_words") or []) or word["it_word"]
        rows.append(dict(pack_mask(u), kind="word", label=u["label"], family=u["family"],
                         eva=eva.get(u["label"]), word=reading, line=word["line_id"], recovered=u["recovered_px"]))

    scols = ["unit_id", "verdict", "suggested_sta", "suggested_eva"]
    suggestions = {s["unit_id"]: s for s in pq.read_table(l11 / "suggestions.parquet", columns=scols,
                   filters=filters + [("origin", "=", "free")]).to_pylist()}
    free_method = settings["reviewed"]["free_method"]
    free = pq.read_table(l10 / "free_units.parquet", columns=MASK_COLUMNS + ["cand_id"],
                         filters=filters + [("method", "in", [free_method, "folio_number"])]).to_pylist()
    for u in free:
        if u["method"] == "folio_number":
            rows.append(dict(pack_mask(u), kind="folio_number"))
        else:
            suggestion = suggestions.pop(u["unit_id"], None)
            if suggestion is None:
                raise ValueError(f"{folio}: no L11 review for free unit {u['unit_id']}")
            rows.append(dict(pack_mask(u), kind="free", suggestion=suggestion["suggested_sta"],
                             suggested_eva=suggestion["suggested_eva"], verdict=suggestion["verdict"]))
    if suggestions:
        raise ValueError(f"{folio}: L11 suggestions refer to absent L10 free units")
    return rows, attachment_masks(l10, folio, free, words)


def write_script(path, name, data):
    path.write_text(f"const {name} = " + json.dumps(data, ensure_ascii=True, separators=(",", ":")) + ";\n",
                    encoding="utf-8")


def build_reviewed(cfg: Config, settings):
    processed = cfg.path_of("processed")
    l10 = processed / settings["reviewed"]["recovery_dir"]
    l11 = processed / settings["reviewed"]["labels_dir"]
    labels = json.loads((l11 / "run.json").read_text())
    if labels["config_hash"] != cfg.hash:
        raise ValueError("L11 and viewer pipeline configs differ")
    for name in ("run.json", "free_units.parquet"):
        if sha256_file(l10 / name) != labels["l10_input_sha256"][name]:
            raise ValueError(f"L11 input mismatch for {l10 / name}")

    out = processed / settings["output_dir"]
    (out / "pages").mkdir(parents=True, exist_ok=True)
    (out / "scans").mkdir(exist_ok=True)
    folios = cfg.pilot_folios if settings["pages"] == "all" else settings["pages"]
    eva = sta_to_eva(cfg)
    # Use one family palette throughout the manuscript, irrespective of the folio's inventory.
    families = pq.read_table(l10 / "units.parquet", columns=["family"])["family"].unique().to_pylist()
    palette = family_colours([f for f in families if f], settings["tint_saturation"], settings["tint_value"])
    scans = {}
    for i, folio in enumerate(folios):
        image_id = cfg.page(folio)["s1_image_id"]
        if image_id not in scans:
            rgb = load_s1(cfg, folio)
            h, w = rgb.shape[:2]
            size = tuple(round(n * settings["scan_scale"]) for n in (w, h))
            thumbnail = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
            del rgb
            scan = f"scans/{image_id}.jpg"
            if not cv2.imwrite(str(out / scan), cv2.cvtColor(thumbnail, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, settings["jpeg_quality"]]):
                raise OSError(f"Cannot write {scan}")
            scans[image_id] = {"scan": scan, "width": w, "height": h}
        units, attached = page_units(cfg, settings, folio, l10, l11, eva)
        write_script(out / "pages" / f"{i}.js", "PAGE", dict(folio=folio, units=units, attached=attached, **scans[image_id]))
        log.info("%s: %d displayed units", folio, len(units))
    profile = cfg.path.with_suffix(".release.yaml")
    release_version = Config.load(profile, root=cfg.root)["version"] if profile.exists() else None
    write_script(out / "catalog.js", "CATALOG", dict(folios=folios, palette=palette, colours=settings["colours"],
                 version=release_version,
                 config_hash=cfg.hash, viewer_config_hash=hash_config(settings),
                 recover_config_hash=labels["recover_config_hash"], labels_config_hash=labels["labels_config_hash"]))
    assets = Path(__file__).parent
    for name in ("index.html", "reviewed.js"):
        shutil.copyfile(assets / name, out / name)
    return out / "index.html"
