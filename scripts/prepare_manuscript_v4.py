"""Verify the frozen extractions and materialize upstream layers and visual evidence in v4."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq

from scripts.prepare_v3_recovery import prepare
from voynich_glyphs.config import Config
from voynich_glyphs.sources.http import sha256_file


def check_digest(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f"{path}: SHA-256 differs from the frozen build")


def copy_checked(source, dest, digest):
    if dest.is_file() and sha256_file(dest) == digest:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / dest.name
        shutil.copy2(source, staged)
        check_digest(staged, digest)
        staged.replace(dest)


def prepare_inputs(cfg):
    opts = cfg["composition"]
    dest = cfg.path_of("processed")
    roots = {}
    for name, path in opts["sources"].items():
        source = Config.load(cfg.root / path, root=cfg.root)
        if source.hash != opts["config_hashes"][name]:
            raise ValueError(f"{path}: source config hash differs")
        root = source.path_of("processed")
        if root.resolve().is_relative_to(dest.resolve()) or dest.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Input and output trees intersect: {root}, {dest}")
        roots[name] = root
        for rel, digest in opts["sha256"][name].items():
            check_digest(root / rel, digest)
    for path, digest in opts["shared_sha256"].items():
        check_digest(cfg.root / path, digest)

    # Keep upstream row provenance and separate files, so a later v4 rebuild cannot modify v3.
    for rel, digest in opts["sha256"]["v3"].items():
        if Path(rel).parts[0] in opts["inherited_layers"]:
            copy_checked(roots["v3"] / rel, dest / rel, digest)
    for row in pq.read_table(dest / "l3/maps.parquet", columns=["path", "sha256"]).to_pylist():
        rel = Path("l3") / row["path"]
        copy_checked(roots["v3"] / rel, dest / rel, row["sha256"])

    for name, prefixes in opts["evidence"].items():
        for rel, digest in opts["sha256"][name].items():
            if any(Path(rel).is_relative_to(prefix) for prefix in prefixes):
                copy_checked(roots[name] / rel, cfg.path_of("qa") / name / Path(rel).relative_to("qa"), digest)
    # Use the normal L11/review policy paths even for an offline replay. Reading
    # cached judgments is an execution choice and does not change the review table.
    prepare(cfg, cache_only=False)
    check_digest(dest / "l9/candidates.parquet", opts["sha256"]["v3"]["l9/candidates.parquet"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    prepare_inputs(Config.load(parser.parse_args().config))
