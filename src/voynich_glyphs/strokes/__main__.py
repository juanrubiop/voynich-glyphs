"""L4 stroke graphs (M3).

    python -m voynich_glyphs.strokes --config configs/pilot.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from voynich_glyphs.config import Config
from voynich_glyphs.strokes import qa, run


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(sys.stderr)])
    cfg = Config.load(args.config)
    counts = run.run(cfg)
    logging.info("rows written: %s", counts)
    out = cfg.path_of("strokes")
    (out / "run.json").write_text(json.dumps({"layer_version": cfg.layer_version("l4"), "config_hash": cfg.hash},
                                             indent=2) + "\n", encoding="utf-8")
    logging.info("QA report: %s", qa.report(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
