"""Prepare the pinned S1 writing masks and layer configs used by v3 recovery."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml

from voynich_glyphs.config import Config


def prepare(cfg, cache_only):
    spec = cfg["build"]["l9_snapshot"]
    source = cfg.root / spec["directory"]
    dest = cfg.path_of("processed") / "l9"
    if dest.resolve() == source.resolve():
        raise ValueError("The L9 input and output directories coincide")

    # Read each pinned file once. Parse precisely the bytes whose digest was verified.
    def pinned(name):
        data = (source / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != spec["sha256"][name]:
            raise ValueError(f"{source / name}: L9 snapshot SHA-256 differs")
        return data

    run = json.loads(pinned("run.json"))
    pages = cfg.pilot_folios
    if missing := set(pages) - set(run["pages"]):
        raise ValueError(f"L9 snapshot does not contain pages {sorted(missing)}")
    candidates = pq.read_table(pa.BufferReader(pinned("candidates.parquet")))
    candidates = candidates.filter(pc.is_in(candidates["folio"], value_set=pa.array(pages)))
    frames = {p["folio"]: p["s1_image_id"] for p in cfg["pilot"]}
    for folio, image in set(zip(candidates["folio"].to_pylist(), candidates["s1_image_id"].to_pylist(), strict=True)):
        if image != frames[folio]:
            raise ValueError(f"{folio}: L9 candidate is on a different S1 canvas")
    for key in ("config_hash", "coverage_config_hash"):
        if set(candidates[key].unique().to_pylist()) - {run[key]}:
            raise ValueError(f"{source}: candidate {key} differs from the L9 run")

    # Preserve the source hashes on every mask. Only the page selection is new.
    manifest = {k: run[k] for k in ("config_hash", "coverage_config_hash", "model")}
    manifest.update(pages=pages, source=spec, selected_for_config_hash=cfg.hash)
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        pq.write_table(candidates, stage / "candidates.parquet")
        (stage / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
        for name in ("candidates.parquet", "run.json"):
            (stage / name).replace(dest / name)

    # Keep writable caches and the exact secondary configs beside this build. The shared
    # judge cache is a read-through source. Each L11 run pins its actual L10 inputs.
    interim = cfg.path_of("interim") / ("cache_only" if cache_only else "live")
    interim.mkdir(parents=True, exist_ok=True)
    for name in ("labels", "labels_reviewed"):
        lc = Config.load(cfg.root / f"configs/{name}.yaml").data
        lc["model"].update(cfg["build"]["labels"])
        lc["paths"]["read_cache"] = lc["paths"].get("read_cache", lc["paths"]["cache"])
        lc["paths"]["cache"] = str(Path(cfg["paths"]["processed"]) / "label_cache")
        (interim / f"{name}.yaml").write_text(yaml.safe_dump(lc, sort_keys=False))

    rc = Config.load(cfg.root / "configs/recover_reviewed.yaml").data
    if cache_only:
        rc["attachment_review"]["table"] = "l11/cache_only/attachment_checks.parquet"
    (interim / "recover_reviewed.yaml").write_text(yaml.safe_dump(rc, sort_keys=False))

    comparison = Config.load(cfg.root / "configs/comparison_l10.yaml").data
    if cache_only:
        for recovery in comparison["recoveries"]:
            recovery["labels"] += "/cache_only"
    (interim / "comparison_l10.yaml").write_text(yaml.safe_dump(comparison, sort_keys=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--cache-only", action="store_true")
    args = parser.parse_args()
    prepare(Config.load(args.config), args.cache_only)
