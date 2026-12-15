"""Thin entry point: report the compute device and run a short GPU self-check.

    python scripts/check_gpu.py --config configs/pilot.yaml
"""

from voynich_glyphs.compute import main

if __name__ == "__main__":
    raise SystemExit(main())
