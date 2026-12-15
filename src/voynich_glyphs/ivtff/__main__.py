"""Build the M1 transcription tables from L0 inputs.

    python -m voynich_glyphs.ivtff --config configs/pilot.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys

from voynich_glyphs.config import Config
from voynich_glyphs.ivtff import qa, tables


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(sys.stderr)])
    cfg = Config.load(args.config)
    meta = tables.build(cfg)
    logging.info("QA report: %s", qa.report(cfg))
    bad = {r: n for r, n in meta["word_line_mismatches"].items() if n}
    if bad:
        logging.error("per-word conversion disagrees with whole-file conversion: %s", bad)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
