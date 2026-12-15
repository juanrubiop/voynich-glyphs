"""L7 QA reports (M5): regenerate every layer's QA report and pictures from the stored layer outputs, and write
a combined index (qa/index.md) with one summary row per page.

    python -m voynich_glyphs.qa --config configs/pilot.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

import cv2
import pyarrow.parquet as pq

from voynich_glyphs.config import Config
from voynich_glyphs.qa import index
from voynich_glyphs.registration.qa import overlays as _registration_overlays


def regenerate(cfg: Config) -> list[str]:
    """Each layer's report and pictures, from its stored tables (no layer is recomputed)."""
    from voynich_glyphs.glyphs import qa as gqa
    from voynich_glyphs.ink import qa as iqa
    from voynich_glyphs.ivtff import qa as tqa
    from voynich_glyphs.registration import qa as rqa
    from voynich_glyphs.strokes import qa as sqa
    from voynich_glyphs.words import build as wbuild, qa as wqa

    done = [str(tqa.report(cfg))]
    _registration_overlays(cfg)
    done.append(str(rqa.report(cfg)))
    words = pq.read_table(cfg.path_of("words") / "words.parquet").to_pylist()
    wdir = cfg.path_of("qa") / "words"
    wdir.mkdir(parents=True, exist_ok=True)
    from voynich_glyphs.images import load_s1
    for f in dict.fromkeys(w["folio"] for w in words):
        rows = [w for w in words if w["folio"] == f]
        cv2.imwrite(str(wdir / f"{f}_words.jpg"), wbuild._overlay(load_s1(cfg, f), rows, cfg["words"]["qa"]),
                    [cv2.IMWRITE_JPEG_QUALITY, cfg["words"]["qa"]["jpeg_quality"]])
    done.append(str(wqa.report(cfg)))
    iqa.thumbnails(cfg, pq.read_table(cfg.path_of("ink") / "maps.parquet").to_pylist())
    done.append(str(iqa.report(cfg)))
    done.append(str(sqa.report(cfg)))
    units = pq.read_table(cfg.path_of("glyphs") / "units.parquet").to_pylist()
    wrows = pq.read_table(cfg.path_of("agreement") / "words.parquet").to_pylist()
    history = json.loads((cfg.path_of("glyphs") / "run.json").read_text(encoding="utf-8"))["passes"]
    gqa.sheets(cfg, units, wrows)
    done.append(str(gqa.report(cfg, units, wrows, history)))
    return done


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--index-only", action="store_true", help="only rewrite qa/index.md")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(sys.stderr)])
    cfg = Config.load(args.config)
    if not args.index_only:
        for path in regenerate(cfg):
            logging.info("report: %s", path)
    elif "assembly" in cfg["registration"]:
        # L0/transcription inputs are shared. Render their report alongside the layer CLI reports.
        from voynich_glyphs.ivtff import qa as tqa
        logging.info("report: %s", tqa.report(cfg))
    logging.info("index: %s", index.write(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
