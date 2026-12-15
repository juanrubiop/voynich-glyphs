"""Thin entry point for milestone M5: release.

    python scripts/build_release.py --config configs/pilot.yaml
"""

from voynich_glyphs.release.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
