"""L5 glyph hypotheses and L6 reader agreement (M4).

    python -m voynich_glyphs.glyphs --config configs/pilot.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from voynich_glyphs.config import Config
from voynich_glyphs.glyphs import agreement, qa, run
from voynich_glyphs.schema import load_schema, write_parquet


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--folios", nargs="+", help="limit a faint-word side build to these page keys")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(sys.stderr)])
    cfg = Config.load(args.config)
    if "source_config" in cfg.data.get("faint", {}):
        from voynich_glyphs.glyphs.faint_build import build
        build(cfg, args.folios)
        return 0
    if args.folios:
        ap.error("--folios selects a subset of a faint-word side build")
    gc = cfg["glyphs"]
    units, words, history, model = run.run(cfg)
    metadata = {}
    overlap = agreement.span_iou
    if "faint" in cfg.data:
        from voynich_glyphs.glyphs.faint_build import shared_frame_overlap
        from voynich_glyphs.glyphs.faint_native import apply_faint

        additions, metadata["faint"] = apply_faint(cfg, units, words, model)
        overlap = shared_frame_overlap(additions)
    sdir = cfg.path_of("schemas")
    write_parquet(units, load_schema(sdir / "l5_units.v1.json")[0], cfg.path_of("glyphs") / "units.parquet")
    write_parquet(words, load_schema(sdir / "l5_words.v1.json")[0], cfg.path_of("glyphs") / "words.parquet")
    (cfg.path_of("glyphs") / "run.json").write_text(json.dumps({
        "layer_version": cfg.layer_version("l5"), "config_hash": cfg.hash, "passes": history,
        "final_relative_widths": model.rel_width, "prototype_labels": sorted(model.prototypes), **metadata},
        indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pos, wrows = agreement.compare(units, gc["readers"], gc["qa"]["baseline_method"], gc["qa"]["iou_threshold"],
                                   cfg.layer_version("l6"), cfg.hash, overlap=overlap)
    write_parquet(pos, load_schema(sdir / "l6_positions.v1.json")[0], cfg.path_of("agreement") / "positions.parquet")
    write_parquet(wrows, load_schema(sdir / "l6_words.v1.json")[0], cfg.path_of("agreement") / "words.parquet")
    (cfg.path_of("agreement") / "run.json").write_text(json.dumps(
        {"layer_version": cfg.layer_version("l6"), "config_hash": cfg.hash}, indent=2) + "\n", encoding="utf-8")
    qa.sheets(cfg, units, wrows)
    logging.info("QA report: %s", qa.report(cfg, units, wrows, history))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
