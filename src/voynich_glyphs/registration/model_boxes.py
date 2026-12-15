"""Place words directly in S1 pixels using the model and transcribed loci.

    python -m voynich_glyphs.registration.model_boxes --config configs/manuscript_modelboxes.yaml --folios f9r f71v
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path

from voynich_glyphs.config import Config
from voynich_glyphs.coverage.llm import Judge
from voynich_glyphs.images import load_s1
from voynich_glyphs.registration import qa
from voynich_glyphs.registration.model_placement import place_page
from voynich_glyphs.registration.model_tables import load_targets, make_page, write_page

log = logging.getLogger(__name__)


def _check_plan_home() -> None:
    """codex exec needs a writable home for its state. A redirected home with links to the signed-in
    auth.json is not used: a token refresh there would leave the real sign-in with a rotated-out token."""
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    if home.is_dir() and not os.access(home, os.W_OK):
        raise RuntimeError(f"{home} is read-only: run from a shell (or sandbox) that can write the Codex home")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--folios", nargs="+", required=True, help="transcribed folios in the pipeline config")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = Config.load(args.config)
    folios = list(dict.fromkeys(args.folios))
    unknown = set(folios).difference(cfg.pilot_folios)
    if unknown:
        ap.error(f"unknown folios: {', '.join(sorted(unknown))}")
    _check_plan_home()
    judge = Judge(cfg["model_boxes"]["judge"], cfg.root)
    for folio in folios:
        words = load_targets(cfg, folio)
        if not words:
            raise ValueError(f"{folio}: no target words in the transcription tables")
        rgb = load_s1(cfg, folio)
        placed = place_page(rgb, folio, words, cfg, judge)
        page = make_page(cfg, folio, rgb, words, placed, judge.label)
        write_page(cfg, page)
        log.info("%s: placed %d/%d transcription tokens", folio, len(placed), len(words))
    log.info("Registration report: %s", qa.report(cfg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
