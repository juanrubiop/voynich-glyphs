"""L1 registration (M2): word boxes and S2 images into the S1 pixel frame.

    python -m voynich_glyphs.registration --config configs/pilot.yaml [--only boxes|s2]

Writes Parquet tables to paths.registration, overlays and a QA report to paths.qa/registration.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

import cv2

from voynich_glyphs.config import Config
from voynich_glyphs.registration import qa, run_boxes, run_s2
from voynich_glyphs.schema import load_schema, write_parquet


def _write(cfg: Config, name: str, rows: list[dict]) -> None:
    schema, _ = load_schema(cfg.path_of("schemas") / f"{name}.v1.json")
    write_parquet(rows, schema, cfg.path_of("registration") / f"{name.removeprefix('l1_')}.parquet")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", choices=["boxes", "s2", "overlays"],
                    help="overlays: redraw the S2 overlays and the report from the stored tables")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(sys.stderr)])
    cfg = Config.load(args.config)
    qdir = cfg.path_of("qa") / "registration"
    qdir.mkdir(parents=True, exist_ok=True)
    q = cfg["registration"]["qa"]
    if args.only == "overlays":
        if "assembly" in cfg["registration"]:
            qa.overlays(cfg)
            logging.info("QA report: %s", qa.report(cfg))
            return 0
        for p in cfg["pilot"]:
            if p.get("s2"):
                cv2.imwrite(str(qdir / f"{p['folio']}_s2.jpg"), run_s2.overlay_from_tables(cfg, p["folio"]),
                            [cv2.IMWRITE_JPEG_QUALITY, q["jpeg_quality"]])
        logging.info("QA report: %s", qa.report(cfg))
        return 0
    if "assembly" in cfg["registration"]:
        if args.only:
            ap.error("assembled registration publishes boxes and S2 together; omit --only")
        from voynich_glyphs.registration.assembly import assemble

        assemble(cfg)
        qa.overlays(cfg)
        logging.info("Assembled L1 snapshot; QA report: %s", qa.report(cfg))
        return 0
    if args.only in (None, "boxes"):
        pages = run_boxes.run(cfg)
        _write(cfg, "l1_box_pages", [p.page_row for p in pages])
        _write(cfg, "l1_box_lines", [r for p in pages for r in p.line_rows])
        _write(cfg, "l1_boxes", [r for p in pages for r in p.box_rows])
        for p in pages:
            cv2.imwrite(str(qdir / f"{p.folio}_boxes.jpg"), p.overlay, [cv2.IMWRITE_JPEG_QUALITY, q["jpeg_quality"]])
    if args.only in (None, "s2"):
        pages2 = run_s2.run(cfg)
        _write(cfg, "l1_s2_pages", [p.page_row for p in pages2])
        _write(cfg, "l1_s2_images", [r for p in pages2 for r in p.image_rows])
        _write(cfg, "l1_s2_tiles", [r for p in pages2 for r in p.tile_rows])
        for p in pages2:  # overlays are drawn from the stored tables
            cv2.imwrite(str(qdir / f"{p.folio}_s2.jpg"), run_s2.overlay_from_tables(cfg, p.folio),
                        [cv2.IMWRITE_JPEG_QUALITY, q["jpeg_quality"]])
    path = qa.report(cfg)
    logging.info("QA report: %s", path)
    (cfg.path_of("registration") / "run.json").write_text(
        json.dumps({"layer_version": cfg.layer_version("l1"), "config_hash": cfg.hash}, indent=2) + "\n",
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
