"""L8 release package (SPEC section 9), built from the layer outputs into paths.release/<name>-<version>/.

Contents: all layer tables (Parquet) and run metadata, the L3 maps, schemas, the config, the checksum pins,
the QA index, reports, notes and pictures, a datasheet, BUILD.json (commit, config hash, environment, licence
status) and MANIFEST.tsv (path, bytes, SHA-256 of every file). Never included: page images and transcription
files (data/raw), compiled tools.

A config can have a sibling .release.yaml selecting the manuscript tables and S1 assets.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

from voynich_glyphs.config import Config
from voynich_glyphs.release import manuscript
from voynich_glyphs.release.datasheet import datasheet, manuscript_datasheet
from voynich_glyphs.release.manuscript import StaleOutputs, copy_outputs, profile_for
from voynich_glyphs.sources.http import sha256_file

LAYER_DIRS = [("l0", "l0_manifest"), ("transcriptions", "transcriptions"), ("l1", "registration"),
              ("l2", "words"), ("l3", "ink"), ("l4", "strokes"), ("l5", "glyphs"), ("l6", "agreement")]
PACKAGES = ["numpy", "opencv-python-headless", "pillow", "pyarrow", "scikit-image", "scipy", "tifffile",
            "imagecodecs", "pyyaml", "requests"]


def layer_paths(cfg: Config) -> dict[str, Path]:
    """Layer inputs, including the original L0 file and both passes of manuscript recovery and review."""
    paths = {name: cfg.path_of(key) for name, key in LAYER_DIRS}
    profile = profile_for(cfg)
    if profile:
        paths.update((name, cfg.path_of("processed") / name) for name in profile["layers"])
    return paths


def _git(cfg: Config, *args) -> str:
    return subprocess.run(["git", *args], cwd=cfg.root, capture_output=True, text=True, check=True).stdout.strip()


def check_fresh(cfg: Config) -> None:
    """Check that the layer outputs belong to the requested extraction and source configs."""
    import pyarrow.parquet as pq

    if profile := profile_for(cfg):
        manuscript.check_fresh(cfg, profile, layer_paths(cfg))
        return
    stale = []
    for _, key in LAYER_DIRS:
        src = cfg.path_of(key)
        for f in ([src] if src.is_file() else sorted(src.glob("*.parquet"))):
            hashes = set(pq.read_table(f, columns=["config_hash"]).column(0).to_pylist())
            if hashes != {cfg.hash}:
                stale.append(f"{f.relative_to(cfg.root)}: {sorted(hashes)}")
    if stale:
        raise StaleOutputs(f"outputs not built with config hash {cfg.hash}; rebuild first:\n" + "\n".join(stale))


def _copy_pilot(cfg: Config, out: Path) -> None:
    rc = cfg["release"]
    for name, key in LAYER_DIRS:
        src = cfg.path_of(key)
        dst = out / "tables" / name
        dst.mkdir(parents=True, exist_ok=True)
        files = [src] if src.is_file() else sorted(p for p in src.glob("*") if p.suffix in (".parquet", ".json"))
        for f in files:
            shutil.copy2(f, dst / f.name)
    if rc["include_maps"]:
        shutil.copytree(cfg.path_of("ink") / "maps", out / "maps")
    (out / "config").mkdir()
    shutil.copy2(cfg.path, out / "config" / Path(cfg.path).name)
    if rc["include_qa"]:
        qa = cfg.path_of("qa")
        shutil.copytree(qa, out / "qa", ignore=shutil.ignore_patterns(*rc["qa_exclude"]))


def _write_package(cfg: Config, out: Path, profile: Config | None, allow_stale: bool) -> None:
    rc = cfg["release"].copy()
    if profile:
        rc.update(name=profile["name"], version=profile["version"])
        inventory = copy_outputs(cfg, profile, layer_paths(cfg), out)
    else:
        if not allow_stale:
            check_fresh(cfg)
        _copy_pilot(cfg, out)
    shutil.copytree(cfg.path_of("schemas"), out / "schemas", dirs_exist_ok=True)
    (out / "manifest").mkdir()
    shutil.copy2(cfg.path_of("pins"), out / "manifest" / cfg.path_of("pins").name)
    commit = _git(cfg, "rev-parse", "HEAD")
    dirty = bool(_git(cfg, "status", "--porcelain", "--untracked-files=no"))
    # The commit time, not the wall clock, so rebuilding the same commit gives a byte-identical package.
    source_date = datetime.fromtimestamp(int(_git(cfg, "show", "-s", "--format=%ct", "HEAD")),
                                         timezone.utc).isoformat(timespec="seconds")
    build_info = {
        "name": rc["name"], "version": rc["version"], "source_date": source_date,
        "git_commit": commit, "git_dirty": dirty, "config": Path(cfg.path).name, "config_hash": cfg.hash,
        "layer_versions": cfg["project"]["layer_versions"], "python": platform.python_version(),
        "platform": platform.platform(), "packages": {p: _version(p) for p in PACKAGES},
        "private": rc["private"], "licences": rc["licences"], "not_included": rc["not_included"],
    }
    if profile:
        build_info.update(tables=inventory, image_source=profile["source"], release_config=profile.path.name,
                          release_config_hash=profile.hash)
        build_info["layer_versions"] = {Path(key).parts[1]: value["layer_version"] for key, value in inventory.items()}
    (out / "BUILD.json").write_text(json.dumps(build_info, indent=2) + "\n", encoding="utf-8")
    sheet = manuscript_datasheet(cfg, build_info, out) if profile else datasheet(cfg, build_info)
    (out / "DATASHEET.md").write_text(sheet, encoding="utf-8")
    rows = ["path\tbytes\tsha256"]
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.tsv":
            rows.append(f"{p.relative_to(out).as_posix()}\t{p.stat().st_size}\t{sha256_file(p)}")
    (out / "MANIFEST.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")


def build(cfg: Config, allow_stale: bool = False) -> Path:
    profile = profile_for(cfg)
    settings = profile or cfg["release"]
    dest = cfg.path_of("release")
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f"{settings['name']}-{settings['version']}"
    if profile and allow_stale:
        raise ValueError("the manuscript release requires verified layer provenance")
    # Keep the previous complete package if a source file fails validation or the disk fills.
    with TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp) / "package"
        stage.mkdir()
        _write_package(cfg, stage, profile, allow_stale)
        previous = Path(tmp) / "previous"
        if out.exists():
            out.rename(previous)
        try:
            stage.rename(out)
        except OSError:
            if previous.exists():
                previous.rename(out)
            raise
    return out


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None
