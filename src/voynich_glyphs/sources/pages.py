"""Page list for the whole manuscript: every transcription folio matched to its S1 image (IIIF canvas).

    python -m voynich_glyphs.sources.pages --config configs/pilot.yaml --out configs/manuscript_pages.yaml

Folios (ZL transcription page headers) whose canvas label is exactly their number and side (f17r -> "17r")
are matched by label. Foldout panels (f67r1, f85r2, ...) share or split canvases: each is matched to the
canvas, among those whose label names its leaf and side, where the global fit of its voynichese word boxes
(the L1 fit) lands at the typical box-to-S1 scale (within page_matching.scale_tolerance) with the highest box
coverage (ink inside the boxes over ink around them), NCC breaking ties; the figures are written next to the
entry. Canvases left without a folio (other views of foldout panels, flyleaves, covers) are added as
coverage-only pages (canvas_<image id>, no boxes, no transcription). Box files named differently from the
transcription folio (f101r -> f101r1) are recorded as box_folio. The output is a config fragment (the page
list) read by configs/manuscript.yaml; it is generated, then committed, and not edited by hand.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import tifffile

from voynich_glyphs.config import Config
import numpy as np
import yaml

from voynich_glyphs.registration.fit import coverage, global_fit
from voynich_glyphs.registration.ink import ink_proxy
from voynich_glyphs.sources.s1 import canvas_index, canvas_label

log = logging.getLogger(__name__)


def zl_folios(cfg: Config) -> list[str]:
    path = next(f for f in cfg["sources"]["transcriptions"]["files"] if f["id"] == "ZL")["path"]
    text = (cfg.path_of("raw") / "transcriptions" / Path(path).name).read_text(encoding="latin-1")
    return re.findall(r"^<(f[^.>]+)>", text, re.M)


def box_folios(cfg: Config) -> dict[str, bytes]:
    with zipfile.ZipFile(cfg.path_of("raw") / "boxes" / "voynichese_data.zip") as z:
        return {Path(n).stem: z.read(n) for n in z.namelist() if n.endswith(".xml")}


def build(cfg: Config, pm: dict) -> list[dict]:
    rc = cfg["registration"]
    manifest = json.loads((cfg.path_of("raw") / "s1" / "iiif" / "manifest.json").read_text(encoding="utf-8"))
    canvases = [(canvas_label(c), iid) for iid, c in canvas_index(manifest).items()]
    by_label = {lab: iid for lab, iid in canvases if re.fullmatch(r"\d+[rv]", lab)}
    boxes = box_folios(cfg)
    zl = zl_folios(cfg)
    s2 = {p["folio"] for p in cfg["pilot"] if p.get("s2")}
    ink_cache = {}

    def fit(iid: str, xml: bytes) -> tuple[float, float, float]:
        """(NCC, scale, median box coverage) of the folio's boxes on the canvas; NaNs if they do not fit."""
        if iid not in ink_cache:
            rgb = tifffile.imread(cfg.path_of("raw") / "s1" / f"{iid}.tif")
            ip = rc["ink_proxy"]
            ink_cache[iid] = (ink_proxy(rgb, ip["channel"], ip["blackhat_kernel_px"], rc["work_downsample"]),
                              ink_proxy(rgb, ip["channel"], ip["blackhat_kernel_px"], rc["refine_downsample"]),
                              rgb.shape[0])
        ink_w, ink_r, h = ink_cache[iid]
        root = ET.fromstring(xml)
        rects = [(float(w.get("x")), float(w.get("y")), float(w.get("width")), float(w.get("height")))
                 for w in root.findall("word")]
        try:
            gf = global_fit(ink_w, rects, h, int(root.get("height")), rc["work_downsample"], rc["boxes"]["global"])
        except ValueError:
            return float("nan"), float("nan"), float("nan")
        cov = coverage(ink_r, [gf.apply(r) for r in rects], rc["refine_downsample"], rc["boxes"]["coverage_ring_px"])
        cov = cov[np.isfinite(cov)]
        return gf.score, gf.scale, float(np.median(cov)) if len(cov) else float("nan")

    # typical scale from label-matched pages with boxes
    labelled = [f for f in zl if f[1:] in by_label and f in boxes]
    sample = [labelled[i] for i in np.linspace(0, len(labelled) - 1, pm["typical_sample"]).round().astype(int)]
    typical = float(np.nanmedian([fit(by_label[f[1:]], boxes[f])[1] for f in sample]))
    log.info("typical box-to-S1 scale %.3f from %d pages", typical, len(sample))

    pages = []
    for folio in zl:
        entry = {"folio": folio}
        bf = folio if folio in boxes else next((b for b in boxes if b not in zl and b.startswith(folio)
                                                and b[len(folio):].isdigit()), None)
        if bf and bf != folio:
            entry["box_folio"] = bf
        m = re.match(r"f(\d+)([rv])", folio)
        if folio in pm["special"]:
            lab = pm["special"][folio]
            entry.update(s1_label=lab, s1_image_id=next(i for l, i in canvases if l == lab), match="special")
        elif m and f"{m[1]}{m[2]}" in by_label and folio == f"f{m[1]}{m[2]}":
            entry.update(s1_label=f"{m[1]}{m[2]}", s1_image_id=by_label[f"{m[1]}{m[2]}"], match="label")
        else:
            cands = [(lab, iid) for lab, iid in canvases if m and re.search(rf"\b{m[1]}{m[2]}\b", lab)]
            if not cands:
                log.warning("%s: no canvas names it", folio)
                continue
            if bf is None or len(cands) == 1:
                lab, iid = cands[0]
                entry.update(s1_label=lab, s1_image_id=iid, match="only candidate" if len(cands) == 1 else
                             "first candidate (no boxes)")
            else:
                res = [(fit(iid, boxes[bf]), lab, iid) for lab, iid in cands]
                ok = [r for r in res if np.isfinite(r[0][1]) and abs(np.log(r[0][1] / typical)) <= pm["scale_tolerance"]]
                pool, how = (ok, "box fit") if ok else (res, "box fit, UNRESOLVED (no candidate at the typical scale)")
                # coverage decides when it is informative; otherwise the scale nearest the typical one
                ci = pm["coverage_informative"]
                (ncc, sc, cv), lab, iid = max(pool, key=lambda r: (
                    r[0][2] if np.isfinite(r[0][2]) and r[0][2] >= ci else 0.0,
                    -abs(np.log(r[0][1] / typical)) if np.isfinite(r[0][1]) else -np.inf))
                entry.update(s1_label=lab, s1_image_id=iid, match=how,
                             fit=[f"{l2} ({i2}): ncc {a:.3f}, scale {b:.3f}, coverage {c:.2f}"
                                  for (a, b, c), l2, i2 in res])
        entry["s2"] = folio in s2
        pages.append(entry)
        log.info("%s -> %s (%s)", folio, entry["s1_label"], entry["match"])
    used = {p["s1_image_id"] for p in pages}
    for lab, iid in canvases:
        if iid not in used and lab not in pm["coverage_only_exclude"]:
            pages.append({"folio": f"canvas_{iid}", "s1_label": lab, "s1_image_id": iid, "s2": False,
                          "match": "coverage only (no transcription folio on this canvas)"})
            log.info("canvas_%s (%s): coverage only", iid, lab)
    return pages


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--matching", required=True, help="config holding the page_matching section")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    cfg = Config.load(args.config)
    pm = yaml.safe_load(Path(args.matching).read_text(encoding="utf-8"))["page_matching"]
    pages = build(cfg, pm)
    lines = ["# Generated by: python -m voynich_glyphs.sources.pages (do not edit by hand; regenerate).",
             "# match: label = canvas label equals the folio; box fit = canvas where the folio's word boxes fit at",
             "# the typical scale with the best coverage (figures below the entry); coverage only = canvas with no",
             "# transcription folio, checked for writing only.",
             "pilot:"]
    for p in pages:
        extra = {k: v for k, v in p.items() if k not in ("folio", "s1_label", "s1_image_id", "s2", "box_folio",
                                                         "match", "fit")}
        assert not extra
        bf = f', box_folio: {p["box_folio"]}' if "box_folio" in p else ""
        lines.append(f'  - {{folio: {p["folio"]}, s1_label: {json.dumps(p["s1_label"])}, '
                     f's1_image_id: "{p["s1_image_id"]}", s2: {str(p["s2"]).lower()}{bf}}}  # {p["match"]}')
        for line in p.get("fit", []):
            lines.append(f"    #   {line}")
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("%d pages -> %s", len(pages), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
