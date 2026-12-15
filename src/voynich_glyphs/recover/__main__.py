"""L10 recover: L9 writing attached to transcribed words, glyph segmentation and agreement rerun with it.

    python -m voynich_glyphs.recover --config configs/pilot.yaml --recover configs/recover.yaml [--l9-name NAME]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys


from voynich_glyphs.config import Config
from voynich_glyphs.recover import qa, run as R
from voynich_glyphs.schema import load_schema, write_parquet

log = logging.getLogger("voynich_glyphs.recover")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--recover", required=True)
    ap.add_argument("--l9-name", help="read the L9 run made with --name NAME (l9_NAME) instead of l9")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        stream=sys.stderr)
    cfg = Config.load(args.config)
    rc = Config.load(args.recover).data
    if "source_config" in cfg.data.get("faint", {}) and not args.l9_name:
        from voynich_glyphs.glyphs.faint_build import build
        snapshot = Config.load(cfg.root / cfg["faint"]["recover_config"]).data
        if R.recover_hash(rc) == R.recover_hash(snapshot):
            build(cfg)
            return 0
    l9 = cfg.path_of("processed") / (f"l9_{args.l9_name}" if args.l9_name else "l9")
    res = R.run(cfg, rc, l9)
    out, sdir = cfg.path_of("processed") / rc.get("output_dir", "l10"), cfg.path_of("schemas")
    for key, schema, fname in (("attachments", "l10_attachments", "attachments"),
                               ("free_units", "l10_free_units", "free_units"), ("units", "l10_units", "units"),
                               ("words", "l10_words", "words"), ("positions", "l10_positions", "positions"),
                               ("agreement", "l10_agreement", "agreement")):
        version = 2 if key == "attachments" or (key == "free_units" and res["attachment_review"]) else 1
        write_parquet(res[key], load_schema(sdir / f"{schema}.v{version}.json")[0], out / f"{fname}.parquet",
                      group_by="folio" if key in ("units", "positions") else None)
    if res["attachment_review"] is not None:
        for key in ("attachment_routes", "excluded_pieces"):
            schema, _ = load_schema(sdir / f"l10_{key}.v1.json")
            write_parquet(res[key], schema, out / f"{key}.parquet")
    l9_run = json.loads((l9 / "run.json").read_text()) if (l9 / "run.json").exists() else {}
    (out / "run.json").write_text(json.dumps({
        "layer_version": rc["layer_version"], "config_hash": cfg.hash, "recover_config_hash": R.recover_hash(rc),
        "l9_dir": str(l9.relative_to(cfg.root)), "l9_pages": l9_run.get("pages"),
        **{key: res[key] for key in ("writing_pixels", "faint") if key in res},
        "attachment_parameters": rc["attach"], "attachment_review": res["attachment_review"],
        "l9_coverage_config_hash": l9_run.get("coverage_config_hash"), "passes": res["history"]},
        indent=2) + "\n", encoding="utf-8")
    log.info("QA report: %s", qa.report(cfg, rc, res, l9_run.get("pages")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
