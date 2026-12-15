#!/usr/bin/env bash
# Whole-manuscript build: sources (verify, no new downloads expected), then every layer, with configs/manuscript.yaml.
# The S2 records are shared with the pilot (same files; the Drive folder is not listed again).
# Usage: scripts/build_manuscript.sh [first_layer]   e.g. "ink" resumes from L3 and skips the sources step.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
C=configs/manuscript.yaml
LAYERS=(ivtff registration words ink strokes glyphs qa)
FROM=${1:-}
if [[ -z "$FROM" ]]; then
  mkdir -p data/interim/manuscript/l0
  cp data/interim/l0/S2.records.jsonl data/interim/manuscript/l0/
  "$PY" -m voynich_glyphs.sources --config "$C" --only s1,transcriptions,boxes,reftools
  "$PY" -m voynich_glyphs.sources --config "$C" --manifest-only
elif [[ ! " ${LAYERS[*]} " =~ " $FROM " ]]; then
  echo "unknown layer: $FROM (one of: ${LAYERS[*]})" >&2; exit 2
fi
started=${FROM:+no}
for layer in "${LAYERS[@]}"; do
  [[ "$layer" == "$FROM" ]] && started=
  [[ -n "$started" ]] && continue
  echo "=== $layer $(date -Is)"
  "$PY" -m "voynich_glyphs.$layer" --config "$C"
done
echo "=== done $(date -Is)"
