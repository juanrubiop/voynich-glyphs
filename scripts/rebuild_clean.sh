#!/usr/bin/env bash
# Rebuild every layer from a clean clone of the committed repository (M5 acceptance check).
#
#   scripts/rebuild_clean.sh [DEST]          (default DEST: scratch/clean-rebuild)
#
# The clone reuses the pinned raw inputs (data/raw, linked read-only by symlink) and a copy of the fetch
# records (data/interim/l0); it runs its own code (PYTHONPATH) with this checkout's virtual environment.
# Compare afterwards with:
#   .venv/bin/python -m voynich_glyphs.release.verify --config configs/pilot.yaml --other DEST
set -euo pipefail
REPO="$(git rev-parse --show-toplevel)"
DEST="${1:-$REPO/scratch/clean-rebuild}"
CONFIG=configs/pilot.yaml
PY="$REPO/.venv/bin/python"
rm -rf "$DEST"
git clone --quiet "$REPO" "$DEST"
mkdir -p "$DEST/data/interim"
ln -s "$REPO/data/raw" "$DEST/data/raw"
cp -r "$REPO/data/interim/l0" "$DEST/data/interim/l0"
cd "$DEST"
export PYTHONPATH="$DEST/src"
"$PY" -c "import voynich_glyphs, sys; assert voynich_glyphs.__file__.startswith('$DEST'), voynich_glyphs.__file__"
"$PY" -m voynich_glyphs.sources --config "$CONFIG" --manifest-only
for layer in ivtff registration words ink strokes glyphs; do
  "$PY" -m "voynich_glyphs.$layer" --config "$CONFIG"
done
echo "clean rebuild done: $DEST (commit $(git rev-parse --short HEAD))"
