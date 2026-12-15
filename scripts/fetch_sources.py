"""Thin entry point for milestone M0: fetch pilot sources and build L0.

    python scripts/fetch_sources.py --config configs/pilot.yaml
"""

from voynich_glyphs.sources.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
