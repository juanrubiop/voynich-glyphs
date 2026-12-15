#!/usr/bin/env bash
# Build the v3 manuscript or an expanded page-subset config through reviewed L10 and L11.
set -euo pipefail
cd "$(dirname "$0")/.."
checkout=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
py=${PYTHON:-$checkout/.venv/bin/python}
export PYTHONPATH="$PWD/src"
unset OPENAI_API_KEY

cfg=configs/manuscript_v3.yaml
first=registration
cache=()
layers=(registration words ink strokes glyphs qa prepare recover labels recover_reviewed verify labels_reviewed comparison)
while (( $# )); do
    case "$1" in
        --config) cfg=$2; shift 2 ;;
        --from) first=$2; shift 2 ;;
        --cache-only) cache=(--cache-only); shift ;;
        *) echo "Usage: $0 [--config FILE] [--from STAGE] [--cache-only]" >&2; exit 2 ;;
    esac
done
if [[ ! " ${layers[*]} " =~ " $first " ]]; then
    echo "Expected a starting stage from ${layers[*]}" >&2
    exit 2
fi
readarray -t settings < <("$py" -c '
from voynich_glyphs.config import Config
import sys
cfg = Config.load(sys.argv[1])
b = cfg["build"]
print(b["heavy_lock"], b["min_available_gib"], b["memory_poll_seconds"], cfg.path_of("interim"), sep="\n")
' "$cfg")
lock="$checkout/${settings[0]}"
interim=${settings[3]}/live
if (( ${#cache[@]} )); then interim=${settings[3]}/cache_only; fi

heavy() (
    flock -x 9
    until LC_ALL=C free -g | awk -v need="${settings[1]}" '/^Mem:/ { print; exit !($7 >= need) }'; do
        sleep "${settings[2]}"
    done
    "$@"
) 9>>"$lock"

for layer in "${layers[@]}"; do
    if [[ -n "$first" && "$first" != "$layer" ]]; then continue; fi
    first=
    echo "$(date -Is) Starting $layer"
    case "$layer" in
        qa) heavy "$py" -m voynich_glyphs.qa --config "$cfg" --index-only ;;
        prepare) "$py" -m scripts.prepare_v3_recovery --config "$cfg" "${cache[@]}" ;;
        recover) heavy "$py" -m voynich_glyphs.recover --config "$cfg" --recover configs/recover.yaml ;;
        labels|labels_reviewed)
            heavy "$py" -m voynich_glyphs.labels --config "$cfg" --labels "$interim/$layer.yaml" "${cache[@]}" ;;
        recover_reviewed) heavy "$py" -m voynich_glyphs.recover --config "$cfg" --recover "$interim/recover_reviewed.yaml" ;;
        verify) heavy "$py" -m voynich_glyphs.recover.verify --config "$cfg" --recover "$interim/recover_reviewed.yaml" ;;
        comparison) heavy "$py" -m scripts.compare_l10 --config "$cfg" --comparison "$interim/comparison_l10.yaml" ;;
        *) heavy "$py" -m "voynich_glyphs.$layer" --config "$cfg" ;;
    esac
done
