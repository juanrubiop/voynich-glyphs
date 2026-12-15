#!/usr/bin/env bash
# Produce the checksummed source consumed by manuscript_v2_fill. Reuse cached model replies.
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON:-$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/.venv/bin/python}"
export PYTHONPATH="$PWD/src"
cfg=configs/manuscript_v2_fill.yaml
source_cfg=configs/model_fill_source.yaml
out=data/processed/manuscript_v2_fill/diagnosis
"$py" -m voynich_glyphs.registration.relink --config "$cfg" --out "$out/relinked_boxes.parquet"
"$py" scripts/diagnose_box_gaps.py --baseline-config configs/manuscript_v2.yaml \
    --config "$source_cfg" --alignment-config "$cfg" \
    --inventory data/processed/manuscript_v2/comparison/missing_words.csv \
    --out "$out" --relinked-boxes "$out/relinked_boxes.parquet" \
    --overlays f70r2 f86v3 f69r f85r2 f49v f57v f106r f101v canvas_1006250
env -u OPENAI_API_KEY "$py" -m voynich_glyphs.registration.model_fill --config "$source_cfg" "$@"
