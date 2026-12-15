"""L9 coverage (see configs/coverage.yaml).

    python -m voynich_glyphs.coverage --config configs/pilot.yaml --coverage configs/coverage.yaml
    python -m voynich_glyphs.coverage ... --pages f26r,f75r --max-tiles 3     # small test
    python -m voynich_glyphs.coverage ... --dry-run                           # images and call counts, no calls
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from voynich_glyphs import rle
from voynich_glyphs.config import Config
from voynich_glyphs.coverage import candidates as C
from voynich_glyphs.coverage import run as R
from voynich_glyphs.images import load_s1
from voynich_glyphs.schema import load_schema, stored, write_parquet

log = logging.getLogger("voynich_glyphs.coverage")


def report(cfg: Config, cc: dict, cands: list[dict], calls: list[dict], cal: dict, judge, folios, qa: Path) -> Path:
    qa.mkdir(parents=True, exist_ok=True)
    real = [c for c in cands if c["origin"] != "planted_outlined"]
    planted = [c for c in cands if c["origin"] == "planted_outlined"]
    L = ["# L9 coverage report", "",
         f"Pipeline config `{cfg.hash}`, coverage config `{R.coverage_hash(cc)}`, model `{cc['model']['name']}`, "
         f"{cc['model']['repeats']} repeats per image. Verdicts are the model's votes, a proxy, not ground truth.", "",
         f"Calls: {len(calls)} ({sum(c['cached'] for c in calls)} from cache, "
         f"{sum(c['error'] is not None for c in calls)} failed). Estimated spend: this run "
         f"{judge.spent_run:.2f} USD, cache total {judge.spent:.2f} USD.", "",
         "## Calibration (planted real glyph units)", ""]
    ok = sum(c["verdict"] == "writing" for c in planted)
    okm = sum(c["verdict"] in ("writing", "mixed") for c in planted)
    L.append(f"- Shown outlined as if not extracted: {ok} of {len(planted)} judged writing"
             f" ({100 * ok / len(planted):.0f}%); {okm} ({100 * okm / len(planted):.0f}%) writing or mixed."
             if planted else "- No outlined planted units.")
    hits = [any(v) for v in cal.values()]
    per_call = [x for v in cal.values() for x in v]
    L.append(f"- Shown untinted without an outline: pointed to in at least one call for {sum(hits)} of {len(hits)}"
             f" ({100 * sum(hits) / len(hits):.0f}%); in {100 * sum(per_call) / len(per_call):.0f}% of calls."
             if hits else "- No unmarked planted units.")
    conf = [c for c in real if c["n_confirm"] is not None]
    flipped = sum(c["round1_verdict"] == "writing" and c["verdict"] != "writing" for c in conf)
    rescued = sum(c["round1_verdict"] != "writing" and c["verdict"] == "writing" for c in conf)
    L += ["", f"Confirmation: {len(conf)} candidates shown alone; {flipped} tile-vote writing verdicts overturned, "
          f"{rescued} candidates with minority writing votes confirmed as writing.", ""]
    L += ["## Per page", "", "| folio | candidates | sent | writing | mixed | drawing | stain | unsure | no answer | "
          "too large | round 2 | writing px |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for f in folios:
        rows = [c for c in real if c["folio"] == f]
        v = Counter(c["verdict"] for c in rows)
        sent = sum(not c["verdict"].startswith("not_sent") for c in rows)
        L.append(f"| {f} | {len(rows)} | {sent} | {v['writing']} | {v['mixed']} | {v['drawing']} | {v['stain']} | "
                 f"{v['unsure']} | "
                 f"{v['no_answer']} | {v['not_sent:too_large']} | {sum(c['round'] == 2 for c in rows)} | "
                 f"{sum(c['area'] for c in rows if c['verdict'] == 'writing')} |")
    L += ["", "Overviews: `qa/coverage/<folio>_overview.jpg` (green: extracted glyph units; magenta: judged "
          "writing; orange: mixed; blue: judged drawing, stain or unsure; grey: not sent)."]
    out = qa / "report.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


def overview(cfg: Config, cc: dict, folio: str, cands: list[dict], qa: Path, scale: float = 0.4) -> None:
    """Overview of the S1 image of ``folio`` (all folios on that image)."""
    import pyarrow.parquet as pq

    iid = cfg.page(folio)["s1_image_id"]
    fs = [p["folio"] for p in cfg["pilot"] if p["s1_image_id"] == iid]
    rgb = load_s1(cfg, folio).astype(np.float32)
    units = [u for u in pq.read_table(cfg.path_of("glyphs") / "units.parquet",
                                      columns=["folio", "method", "threshold", "rle", "region_x0", "region_y0",
                                               "region_w", "region_h"], filters=[("folio", "in", fs)]).to_pylist()
             if u["method"] in cc["covered"]["methods"] and u["threshold"] == cc["covered"]["threshold"]]
    cov = C.covered_mask(units, rgb.shape[:2], 0)
    img = 255 - 0.35 * (255 - rgb)  # faded scan
    img[cov] = [40, 170, 40]
    colours = {"writing": [230, 0, 200], "mixed": [240, 140, 0], "drawing": [30, 110, 230], "stain": [30, 110, 230],
               "unsure": [30, 110, 230]}
    for c in cands:
        if c["s1_image_id"] != iid or c["origin"] == "planted_outlined":
            continue
        m = rle.decode(c["rle"], (c["y1"] - c["y0"], c["x1"] - c["x0"]))
        col = colours.get(c["verdict"], [150, 150, 150])
        sub = img[c["y0"]:c["y1"], c["x0"]:c["x1"]]
        sub[m] = col
    small = cv2.resize(img.clip(0, 255).astype(np.uint8), None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(qa / f"{folio}_overview.jpg"), cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--coverage", required=True)
    ap.add_argument("--pages", help="comma-separated folios (default: all pages of the config)")
    ap.add_argument("--max-tiles", type=int, help="send at most this many round-1 tiles per page (tests)")
    ap.add_argument("--dry-run", action="store_true", help="render images and count calls; no model calls")
    ap.add_argument("--samples", action="store_true", help="save every image sent under qa/coverage/samples")
    ap.add_argument("--name", help="experiment name: outputs go to l9_<name> and coverage_<name> instead")
    ap.add_argument("--cache-only", action="store_true",
                    help="answers from the call cache only, no model calls (misses are recorded as errors); "
                         "writes the tables, e.g. for the pages a running full run has finished")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        stream=sys.stderr)
    for name in ("httpx", "httpx2", "openai"):
        logging.getLogger(name).setLevel(logging.WARNING)
    cfg = Config.load(args.config)
    cc = yaml.safe_load(Path(args.coverage).read_text(encoding="utf-8"))
    folios = args.pages.split(",") if args.pages else cfg.pilot_folios
    suffix = f"_{args.name}" if args.name else ""
    qa = cfg.path_of("qa") / f"coverage{suffix}"
    cands, calls, cal, judge = R.run(cfg, cc, folios, args.dry_run or args.cache_only, args.max_tiles,
                                     qa / "samples" if (args.samples or args.dry_run) else None)
    if args.dry_run:
        n_tiles = len({(c["folio"], c["tile_x0"], c["tile_y0"]) for c in calls if c["round"] == 1})
        log.info("dry run: %d round-1 images, %d calls (round 2 needs answers); samples in %s", n_tiles, len(calls),
                 qa / "samples")
        return 0
    if args.cache_only:
        n_miss = sum(c["error"] == "dry_run" for c in calls)
        log.info("cache only: %d of %d calls not in the cache (recorded with error dry_run)", n_miss, len(calls))
    # Spend depends on what the cache folder holds, not on the result: logged and reported, not stored.
    log.info("estimated spend: this run %.2f USD, cache total %.2f USD", judge.spent_run, judge.spent)
    out = cfg.path_of("processed") / f"l9{suffix}"
    sdir = cfg.path_of("schemas")
    write_parquet(cands, load_schema(sdir / "l9_candidates.v1.json")[0], out / "candidates.parquet")
    write_parquet(stored(calls), load_schema(sdir / "l9_calls.v1.json")[0], out / "calls.parquet")
    (out / "run.json").write_text(json.dumps({"pages": folios, "model": cc["model"]["name"],
                                              "coverage_config_hash": R.coverage_hash(cc), "config_hash": cfg.hash,
                                              "calibration_unmarked": {k[1]: v for k, v in cal.items()}},
                                             indent=2) + "\n")
    done = set()
    for f in folios:
        if cfg.page(f)["s1_image_id"] not in done:
            done.add(cfg.page(f)["s1_image_id"])
            overview(cfg, cc, f, cands, qa)
    log.info("report: %s", report(cfg, cc, cands, calls, cal, judge, folios, qa))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
