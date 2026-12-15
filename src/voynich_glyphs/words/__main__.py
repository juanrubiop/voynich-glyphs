"""L2 lines and words (M2): snap registered boxes to ink and align the readers.

    python -m voynich_glyphs.words --config configs/pilot.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

import cv2

from voynich_glyphs.config import Config
from voynich_glyphs.schema import load_schema, write_parquet
from voynich_glyphs.words import build, qa


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(sys.stderr)])
    cfg = Config.load(args.config)
    pages = build.run(cfg)
    schema_file = "l2_words.v2.json" if build.has_additional_boxes(cfg) else "l2_words.v1.json"
    schema, _ = load_schema(cfg.path_of("schemas") / schema_file)
    write_parquet([r for _, rows, _, _ in pages for r in rows], schema, cfg.path_of("words") / "words.parquet")
    qdir = cfg.path_of("qa") / "words"
    qdir.mkdir(parents=True, exist_ok=True)
    for folio, _, _, overlay in pages:
        cv2.imwrite(str(qdir / f"{folio}_words.jpg"), overlay,
                    [cv2.IMWRITE_JPEG_QUALITY, cfg["words"]["qa"]["jpeg_quality"]])
    (cfg.path_of("words") / "run.json").write_text(json.dumps(
        {"layer_version": cfg.layer_version("l2"), "config_hash": cfg.hash,
         "pages": [info for _, _, info, _ in pages]}, indent=2) + "\n", encoding="utf-8")
    logging.info("QA report: %s", qa.report(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
