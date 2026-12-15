"""Suggest STA labels for L10 free units and review attached ink."""

import argparse
import logging

from voynich_glyphs.config import Config
from voynich_glyphs.labels.run import run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="pipeline config")
    parser.add_argument("--labels", required=True, help="L11 config")
    parser.add_argument("--cache-only", action="store_true",
                        help="report cached answers and outstanding queries under the L11 output's cache_only/")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    report = run(Config.load(args.config), Config.load(args.labels).data, args.cache_only)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
