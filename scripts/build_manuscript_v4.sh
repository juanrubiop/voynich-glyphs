#!/usr/bin/env bash
# Compose the accepted side builds, verify all folios and build the private deliverables.
set -euo pipefail
cd "$(dirname "$0")/.."
checkout=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
py=${PYTHON:-$checkout/.venv/bin/python}
cfg=configs/manuscript_v4.yaml
export PYTHONPATH="$PWD/src"
unset OPENAI_API_KEY
stages=(prepare geometry labels reviewed comparison verify viewer release)
first=prepare
last=release
cache=()
while (( $# )); do
    case "$1" in
        --cache-only) cache=(--cache-only); shift ;;
        --from) first=$2; shift 2 ;;
        --through) last=$2; shift 2 ;;
        *) echo "Usage: $0 [--cache-only] [--from STAGE] [--through STAGE]" >&2; exit 2 ;;
    esac
done
readarray -t settings < <("$py" -c '
from voynich_glyphs.config import Config
import sys
cfg = Config.load(sys.argv[1])
b = cfg["build"]
print(b["heavy_lock"], b["min_available_gib"], b["memory_poll_seconds"], cfg.path_of("processed"), sep="\n")
' "$cfg")
out=${settings[3]}
mkdir -p "$out"
exec 8>>"$out/.build.lock"
flock -x 8
heavy() (
    flock -x 9
    until LC_ALL=C free -g | awk -v need="${settings[1]}" '/^Mem:/ { print; exit !($7 >= need) }'; do
        sleep "${settings[2]}"
    done
    "$@"
) 9>>"$checkout/${settings[0]}"

if [[ " ${stages[*]} " != *" $first "* || " ${stages[*]} " != *" $last "* ]]; then
    echo "Expected stages from ${stages[*]}" >&2
    exit 2
fi
running=false
for stage in "${stages[@]}"; do
    if [[ "$stage" == "$first" ]]; then running=true; fi
    if ! "$running"; then
        if [[ "$stage" == "$last" ]]; then echo "End stage precedes start stage" >&2; exit 2; fi
        continue
    fi
    echo "$(date -Is) Starting $stage"
    case "$stage" in
        prepare) heavy "$py" -m scripts.prepare_manuscript_v4 --config "$cfg" ;;
        geometry) heavy "$py" -m scripts.compose_manuscript_v4 --config "$cfg" ;;
        labels) heavy "$py" -m scripts.labels_v4 --config "$cfg" "${cache[@]}" ;;
        reviewed) heavy "$py" -m scripts.labels_v4 --config "$cfg" --reviewed "${cache[@]}" ;;
        comparison) heavy "$py" -m scripts.compare_l10 --config "$cfg" --comparison "$out/interim/live/comparison_l10.yaml" ;;
        verify) heavy "$py" -m scripts.verify_manuscript_v4 --config "$cfg" ;;
        viewer) heavy "$py" -m voynich_glyphs.viewer.demo --config "$cfg" --viewer configs/viewer_manuscript_v3.yaml ;;
        release) heavy "$py" -m voynich_glyphs.release --config "$cfg" ;;
    esac
    if [[ "$stage" == "$last" ]]; then break; fi
done
