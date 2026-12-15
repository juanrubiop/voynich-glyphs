#!/usr/bin/env bash
# Verify the pinned sources, rebuild L1–L6 and compare against the on-disk v2 revision.
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON:-$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/.venv/bin/python}"
export PYTHONPATH="$PWD/src"
cfg=configs/manuscript_v2_fill.yaml
layers=(registration words ink strokes glyphs qa comparison)
first=${1:-registration}
if [[ ! " ${layers[*]} " =~ " $first " ]]; then
    echo "Expected a starting stage from ${layers[*]}" >&2
    exit 2
fi
read -r lock min_gib poll < <("$py" -c '
from voynich_glyphs.config import Config
import sys
cfg = Config.load(sys.argv[1])
b = cfg["build"]
print(b["heavy_lock"], b["min_available_gib"], b["memory_poll_seconds"])
' "$cfg")
lock="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")/$lock"
for layer in "${layers[@]}"; do
    if [[ -n "$first" && "$first" != "$layer" ]]; then continue; fi
    first=
    echo "$(date -Is) Starting $layer"
    case "$layer" in
        ink|strokes|glyphs)
            (
                flock -x 9
                until free -g | awk -v need="$min_gib" '/^Mem:/ {print; exit !($7 >= need)}'; do
                    sleep "$poll"
                done
                "$py" -m "voynich_glyphs.$layer" --config "$cfg"
            ) 9>>"$lock"
            ;;
        qa) "$py" -m voynich_glyphs.qa --config "$cfg" --index-only ;;
        comparison)
            # Every v2 row must carry the current v2 config hash (licence text is not hashed).
            "$py" scripts/compare_manuscript.py --before configs/manuscript_v2.yaml --after "$cfg"
            "$py" scripts/audit_fill.py --before configs/manuscript_v2.yaml --after "$cfg"
            ;;
        *) "$py" -m "voynich_glyphs.$layer" --config "$cfg" ;;
    esac
done
