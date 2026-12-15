#!/usr/bin/env bash
# With page keys, build an isolated subset. With no arguments, diagnose, extract and verify the manuscript.
set -euo pipefail
cd "$(dirname "$0")/.."
checkout=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
py="${PYTHON:-$checkout/.venv/bin/python}"
export PYTHONPATH="$PWD/src"
cfg=configs/manuscript_v2_faint.yaml
read -r available poll < <("$py" -c '
from voynich_glyphs.config import Config
import sys
p = Config.load(sys.argv[1])["build"]
print(p["min_available_gib"], p["memory_poll_seconds"])
' "$cfg")

heavy() (
    flock 9
    until LC_ALL=C free -g | awk -v need="$available" '/^Mem:/ {exit !($7 >= need)}'; do
        sleep "$poll"
    done
    LC_ALL=C free -g
    "$@"
) 9>>"$checkout/scratch/heavy.lock"

if (( $# )); then
    heavy "$py" -m voynich_glyphs.glyphs --config "$cfg" --folios "$@"
else
    "$py" scripts/faint_diagnosis.py --config "$cfg"
    heavy "$py" -m voynich_glyphs.glyphs --config "$cfg"
    heavy "$py" -m scripts.faint_verify --config "$cfg" --all-sheets
fi
