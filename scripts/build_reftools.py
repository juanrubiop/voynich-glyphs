"""Compile the M1 reference tools (IVTT, bitrans) from their pinned sources.

    python scripts/build_reftools.py --config configs/pilot.yaml
"""

from voynich_glyphs.ivtff.reftools import main

if __name__ == "__main__":
    raise SystemExit(main())
