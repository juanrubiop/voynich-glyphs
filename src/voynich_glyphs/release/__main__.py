"""L8 release package (M5).

    python -m voynich_glyphs.release --config configs/pilot.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys

from voynich_glyphs.config import Config
from voynich_glyphs.release import package


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--allow-stale", action="store_true", help="package outputs built with another config")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(sys.stderr)])
    out = package.build(Config.load(args.config), allow_stale=args.allow_stale)
    logging.info("release package: %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
