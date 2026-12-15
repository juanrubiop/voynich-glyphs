"""Fetch pilot sources and build the L0 manifest.

    python -m voynich_glyphs.sources --config configs/pilot.yaml
    python -m voynich_glyphs.sources --config configs/pilot.yaml --only s1,transcriptions
    python -m voynich_glyphs.sources --config configs/pilot.yaml --manifest-only
    python -m voynich_glyphs.sources --config configs/pilot.yaml --whole-manuscript-s1

--whole-manuscript-s1 downloads every S1 canvas (same client, pins and checks) and writes its records to
<paths.interim>/l0_manuscript, apart from the pilot's L0 records, so the pilot manifest is unchanged.
"""

from __future__ import annotations

import argparse
import logging
import sys

from voynich_glyphs.config import Config
from voynich_glyphs.sources import boxes, manifest, reftools, s1, s2, transcriptions
from voynich_glyphs.sources.common import Context, Pins

FETCHERS = {
    "s1": s1.run,
    "transcriptions": transcriptions.run,
    "boxes": boxes.run,
    "reftools": reftools.run,
    "s2": s2.run,
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", help=f"comma-separated subset of {','.join(FETCHERS)}")
    ap.add_argument("--manifest-only", action="store_true", help="rebuild L0 from existing records")
    ap.add_argument("--unpin", action="append", default=[], metavar="KEY",
                    help="drop the pin for KEY (path under data/raw) and delete the local file, "
                    "so the next fetch acquires it afresh; for pins recorded from bad downloads")
    ap.add_argument("--whole-manuscript-s1", action="store_true",
                    help="download every S1 canvas; records kept apart from the pilot's")
    args = ap.parse_args(argv)

    cfg = Config.load(args.config)
    log_dir = cfg.path_of("interim") / "l0"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stderr), logging.FileHandler(log_dir / "fetch.log")],
    )
    log = logging.getLogger("voynich_glyphs.sources")
    log.info("config %s (hash %s)", cfg.path, cfg.hash)

    if args.whole_manuscript_s1:
        ctx = Context(cfg)
        ctx.records_dir = cfg.path_of("interim") / "l0_manuscript"
        ctx.records_dir.mkdir(parents=True, exist_ok=True)
        recs = s1.run_all(ctx)
        log.info("whole manuscript S1: %d records in %s", len(recs), ctx.records_dir)
        return 0

    if args.unpin:
        pins = Pins(cfg.path_of("pins"))
        for key in args.unpin:
            found = pins.remove(key)
            local = cfg.path_of("raw") / key
            if local.exists():
                local.unlink()
            log.warning("unpinned %s (%s)", key, "was pinned" if found else "had no pin")
        if not args.only and not args.manifest_only:
            return 0

    if not args.manifest_only:
        names = args.only.split(",") if args.only else list(FETCHERS)
        unknown = set(names) - set(FETCHERS)
        if unknown:
            ap.error(f"unknown sources: {sorted(unknown)}")
        ctx = Context(cfg)
        incomplete = []
        for name in names:
            log.info("== %s", name)
            try:
                FETCHERS[name](ctx)
            except s2.IncompleteFetch as exc:
                log.error("%s", exc)
                incomplete.append(name)
        manifest.build(cfg)
        return 2 if incomplete else 0
    manifest.build(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
