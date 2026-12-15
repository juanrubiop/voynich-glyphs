"""Compile the reference tools (IVTT, bitrans) from their pinned C sources.

    python -m voynich_glyphs.ivtff.reftools --config configs/pilot.yaml

Binaries go to ``<paths.tools>/bin``; ``<paths.tools>/build.json`` records the source checksums and the
compiler version. The tools are test oracles only; the pipeline uses the Python implementations.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

import pyarrow.parquet as pq

from voynich_glyphs.config import Config
from voynich_glyphs.sources.http import sha256_file


def build(cfg: Config) -> dict:
    rc = cfg["reference_tools"]
    l0 = {r["key"]: r["sha256"] for r in
          pq.read_table(cfg.path_of("l0_manifest"), columns=["key", "sha256"]).to_pylist()}
    bin_dir = cfg.path_of("tools") / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    cc_version = subprocess.run([rc["cc"], "--version"], capture_output=True, text=True, check=True).stdout
    info = {"cc": rc["cc"], "cc_version": cc_version.splitlines()[0], "cflags": rc["cflags"], "tools": {}}
    for name, key in rc["sources"].items():
        src = cfg.path_of("raw") / key
        sha = sha256_file(src)
        if l0.get(key) != sha:
            raise RuntimeError(f"{key}: checksum {sha} does not match L0 {l0.get(key)}")
        out = bin_dir / name
        subprocess.run([rc["cc"], *rc["cflags"], "-o", str(out), str(src)], check=True, capture_output=True)
        info["tools"][name] = {"source": key, "sha256": sha, "binary": str(out.relative_to(cfg.root))}
    (cfg.path_of("tools") / "build.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    info = build(Config.load(args.config))
    json.dump(info, sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
