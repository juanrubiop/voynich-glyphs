"""L3 ink maps (M3).

    python -m voynich_glyphs.ink --config configs/pilot.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from voynich_glyphs.config import Config
from voynich_glyphs.ink import qa, run
from voynich_glyphs.schema import load_schema, write_parquet


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(sys.stderr)])
    cfg = Config.load(args.config)
    pages = run.run(cfg)
    sdir, out = cfg.path_of("schemas"), cfg.path_of("ink")
    maps = [r for p in pages for r in p.map_rows]
    write_parquet(maps, load_schema(sdir / "l3_maps.v1.json")[0], out / "maps.parquet")
    write_parquet([r for p in pages for r in p.mask_rows], load_schema(sdir / "l3_masks.v1.json")[0],
                  out / "masks.parquet", group_by="folio")
    (out / "run.json").write_text(json.dumps({"layer_version": cfg.layer_version("l3"), "config_hash": cfg.hash},
                                             indent=2) + "\n", encoding="utf-8")
    qa.thumbnails(cfg, maps)
    logging.info("QA report: %s", qa.report(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
