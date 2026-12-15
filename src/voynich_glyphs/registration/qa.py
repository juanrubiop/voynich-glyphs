"""QA report for L1 (Markdown). Figures are registration proxies (SPEC section 8), not accuracy."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from voynich_glyphs.config import Config


def _read(cfg: Config, name: str):
    p = cfg.path_of("registration") / f"{name}.parquet"
    return pq.read_table(p).to_pylist() if p.exists() else []


def _f(v, fmt="{:.2f}"):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else fmt.format(v)


def overlays(cfg: Config) -> None:
    from voynich_glyphs.registration import run_boxes, run_s2

    rdir = cfg.path_of("qa") / "registration"
    rdir.mkdir(parents=True, exist_ok=True)
    jpg = [cv2.IMWRITE_JPEG_QUALITY, cfg["registration"]["qa"]["jpeg_quality"]]
    for kind, table, draw in [("boxes", "box_pages", run_boxes.overlay_from_tables),
                              ("s2", "s2_pages", run_s2.overlay_from_tables)]:
        path = cfg.path_of("registration") / f"{table}.parquet"
        if path.exists():
            folios = set(pq.read_table(path, columns=["folio"]).column("folio").to_pylist())
            for f in cfg.pilot_folios:
                if f in folios:
                    path = rdir / f"{f}_{kind}.jpg"
                    if not cv2.imwrite(str(path), draw(cfg, f), jpg):
                        raise OSError(f"could not write {path}")


def report(cfg: Config) -> Path:
    pages = _read(cfg, "box_pages")
    lines = _read(cfg, "box_lines")
    boxes = _read(cfg, "boxes")
    s2p = _read(cfg, "s2_pages")
    s2i = _read(cfg, "s2_images")
    out: list[str] = []
    w = out.append
    w("# L1 registration: QA report")
    w("")
    model_pages = [p for p in pages if p.get("model") is not None]
    global_legend = "model consensus" if model_pages else "global placement"
    w(f"Config hash `{cfg.hash}`. Figures are proxies (SPEC section 8): they describe agreement between "
      "the boxes or images and the S1 ink, not correctness. Overlays: `qa/registration/<folio>_boxes.jpg` "
      f"(blue: {global_legend}, colours: final boxes per line) and `<folio>_s2.jpg` (S1 in cyan, the S2 "
      "reference band resampled into S1 in red, grey where they agree; arrows: residual tile shifts x"
      f"{cfg['registration']['qa']['arrow_gain']}).")
    w("")
    if model_pages:
        w("## Model word boxes")
        w("")
        w("Found words have an accepted repeat consensus and assigned S1 ink. Repeat IoU is the page median "
          "of each word’s mean IoU with its supporting repeats. Ink coverage is the median inside/ring ink ratio.")
        w("")
        w("| Folio | Model | Targets | Found | Missing | Linked to IT | Repeat IoU | Ink coverage after refinement |")
        w("|---|---|---:|---:|---:|---:|---:|---:|")
        for p in model_pages:
            ious = [b["consensus_iou"] for b in boxes if b["folio"] == p["folio"]
                    and b.get("box_source", p["box_source"]) == p["box_source"]]
            concordance = _f(np.median(ious)) if ious else "n/a"
            w(f"| {p['folio']} | {p['model']} | {p['n_targets']} | {p['n_boxes']} | "
              f"{p['n_targets'] - p['n_boxes']} | {p['n_linked']} | {concordance} | "
              f"{_f(p['coverage_word_median'])} |")
        w("")
        pages = [p for p in pages if p.get("model") is None]
        fitted = {(p["folio"], p.get("box_source")) for p in pages}
        boxes = [b for b in boxes if (b["folio"], b.get("box_source")) in fitted]
        lines = [l for l in lines if (l["folio"], l.get("box_source")) in fitted]
    if pages:
        w("## Word boxes")
        w("")
        w("Coverage: mean ink proxy inside each box divided by the mean in a ring around it "
          f"({cfg['registration']['boxes']['coverage_ring_px']} px), median per page; higher means boxes sit "
          "on ink rather than between lines.")
        w("")
        w("| folio | boxes | linked to IT | lines | scale | coverage global | line | word | "
          "line |shift - field| p90 px | word |shift| p90 px |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for p in pages:
            ls = [l for l in lines if l["folio"] == p["folio"]]
            bs = [b for b in boxes if b["folio"] == p["folio"]]
            lr = np.percentile([np.hypot(l["dx"] - l["field_dx"], l["dy"] - l["field_dy"]) for l in ls], 90)
            wr = np.percentile([np.hypot(b["word_dx"], b["word_dy"]) for b in bs], 90)
            w(f"| {p['folio']} | {p['n_boxes']} | {p['n_linked']} | {p['n_lines']} | {p['scale']:.4f} | "
              f"{_f(p['coverage_global_median'])} | {_f(p['coverage_line_median'])} | "
              f"{_f(p['coverage_word_median'])} | {lr:.1f} | {wr:.1f} |")
        w("")
        deg = [b for b in boxes if b["frame_w"] <= 0 or b["frame_h"] <= 0]
        w(f"- Degenerate boxes in the source data (zero width or height): {len(deg)}"
          + (" (" + ", ".join(f"{b['folio']} `{b['box_text']}`" for b in deg) + ")" if deg else "") + ".")
        cw = np.array([b["coverage_word"] for b in boxes], float)
        w(f"- Boxes with final coverage below 1 (less ink inside than around): "
          f"{int(np.sum(cw < 1))} of {len(cw)}.")
        w(f"- Line groups whose shift was not accepted (no contrast): {sum(not l['accepted'] for l in lines)} "
          f"of {len(lines)}.")
        w("")
    if s2p:
        w("## S2 images")
        w("")
        w("| folio | SIFT inliers | tiles used | raw residual median px | field CV median px | "
          "field CV p90 px | images | low confidence |")
        w("|---|---|---|---|---|---|---|---|")
        for p in s2p:
            w(f"| {p['folio']} | {p['sift_inliers']} | {p['n_tiles_used']}/{p['n_tiles']} | "
              f"{_f(p['residual_raw_median_px'])} | {_f(p['field_cv_median_px'])} | {_f(p['field_cv_p90_px'])} | "
              f"{p['n_images']} | {p['n_low_confidence']} |")
        w("")
        low: dict[str, list[str]] = {}
        for r in s2i:
            if not r["confident"]:
                low.setdefault(r["band"] or r["kind"], []).append(r["folio"])
        if low:
            w("Low-confidence images by band (raw bands: ECC correlation below the minimum; derived images: "
              "validation correlation below the minimum):")
            w("")
            for k in sorted(low):
                w(f"- {k}: {len(low[k])} ({', '.join(sorted(set(low[k])))})")
        w("")
        ecc = {}
        for r in s2i:
            if r["method"] == "ecc_affine":
                ecc.setdefault(r["band"], []).append(r["score"])
        if ecc:
            w("ECC correlation by band (median over pages):")
            w("")
            w(", ".join(f"{b} {np.median(v):.2f}" for b, v in sorted(ecc.items())))
            w("")
    path = cfg.path_of("qa") / "registration" / "report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path
