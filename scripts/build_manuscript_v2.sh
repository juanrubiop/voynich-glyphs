#!/usr/bin/env bash
# Rebuild from the pinned L1 snapshots. An optional first layer resumes a build with the same config.
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON:-$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/.venv/bin/python}"
export PYTHONPATH="$PWD/src"
cfg=configs/manuscript_v2.yaml
layers=(registration words ink strokes glyphs qa)
first=${1:-registration}
if [[ ! " ${layers[*]} " =~ " $first " ]]; then
    echo "Unknown layer $first" >&2
    exit 2
fi
read -r min_gib poll_seconds < <("$py" -c '
from voynich_glyphs.config import Config
import sys
limits = Config.load(sys.argv[1])["build"]
print(limits["min_available_gib"], limits["memory_poll_seconds"])
' "$cfg")
for layer in "${layers[@]}"; do
    if [[ -n "$first" && "$first" != "$layer" ]]; then continue; fi
    first=
    case "$layer" in
        ink|strokes|glyphs)
            while true; do
                memory=$(LC_ALL=C free -g)
                echo "$memory"
                available=$(awk '/^Mem:/ {print $NF}' <<< "$memory")
                if (( available >= min_gib )); then break; fi
                echo "Waiting for $min_gib GiB before $layer" >&2
                sleep "$poll_seconds"
            done
            ;;
    esac
    echo "$(date -Is) Starting $layer"
    if [[ "$layer" == qa ]]; then
        # The layer commands have already rendered the reports and sheets.
        "$py" -m voynich_glyphs.qa --config "$cfg" --index-only
    else
        "$py" -m "voynich_glyphs.$layer" --config "$cfg"
    fi
done
"$py" scripts/compare_manuscript.py --before configs/manuscript.yaml --after "$cfg"
