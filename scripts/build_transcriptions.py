"""Thin entry point for milestone M1: build the transcription tables.

    python scripts/build_transcriptions.py --config configs/pilot.yaml
"""

from voynich_glyphs.ivtff.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
